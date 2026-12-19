"""Compare two axes using the same physical pixels. No changes to the primary estimator."""
from __future__ import annotations
import argparse,csv,gzip,io,time
from pathlib import Path
import numpy as np
import cv2

def scan(road,curb,clear,r,vertical=False):
    """Walk inward from curb contacts. Return exact pairs and exceptional new pairs separately."""
    if isinstance(r,bool) or not isinstance(r,int) or r < 1:
        raise ValueError("r must be a positive integer")
    if road.shape!=curb.shape or clear.shape!=road.shape or any(a.dtype!=bool or a.ndim!=2 for a in (road,curb,clear)):
        raise ValueError("expected co-registered masks")
    if np.any(road&curb):
        raise ValueError("overlap")
    w=road.shape[1]
    d,c=(road.T,curb.T) if vertical else (road,curb)
    size=d.shape[1]
    if size<3*r:
        return np.empty((0,2),np.intp),np.empty((0,2),np.intp)
    groups=[[],[]]
    for sign in (1,-1):
        u,v=d[:,::sign],c[:,::sign]
        row,col=np.nonzero(v[:,:-1]&u[:,1:])
        col=col+1
        if not len(row):continue
        # Find the first nonroad pixel in the next 6r cells or the image border.
        xx=col[:,None]+np.arange(6*r)
        inside=(xx<size)&u[row[:,None],np.minimum(xx,size-1)]
        width=np.where(inside.all(axis=1),6*r,(~inside).argmax(axis=1))
        j=col+width
        other=(j<size)&v[row,np.minimum(j,size-1)]
        regular=(width>=3*r)&((width>=6*r)|~other)
        special=other&(width==4*r)
        for a,ok in enumerate((regular,special)):
            rr=row[ok,None]
            cc=col[ok,None]+np.arange(r)
            if sign<0:cc=size-1-cc
            near=(cc*w+rr if vertical else rr*w+cc).ravel()
            far=near+sign*(w if vertical else 1)*2*r
            valid=clear.ravel()[near]&clear.ravel()[far]
            groups[a].append(np.column_stack((near[valid],far[valid])))
    def combine(batches):
        if not batches:return np.empty((0,2),np.intp)
        x=np.concatenate(batches)
        return x[np.argsort(x[:,0])]
    old,added=map(combine,groups)
    all_pairs=combine([old,added])
    assert len(np.unique(all_pairs))==all_pairs.size
    assert np.all(road.ravel()[all_pairs])
    return old,all_pairs

def overlap_sets(h,v):
    _,a,b=np.intersect1d(h[:,0],v[:,0],assume_unique=True,return_indices=True)
    ih=np.ones(len(h),bool);iv=np.ones(len(v),bool)
    ih[a]=False;iv[b]=False
    return dict(Honly=h[ih],Vonly=v[iv],BothH=h[a],BothV=v[b])

def compare(road,curb,clear,r):
    h,h4=scan(road,curb,clear,r)
    v,v4=scan(road,curb,clear,r,vertical=True)
    parts=overlap_sets(h,v)
    assert np.array_equal(parts['BothH'][:,0],parts['BothV'][:,0])
    return dict(H=h,V=v,H4=h4,V4=v4,**parts)

def sizes(x):
    out={k:len(a)for k,a in x.items()}
    out['U']=out['Honly']+out['Vonly']+out['BothH']
    assert out['U']==out['H']+out['V']-out['BothV']
    return out

def counts(x,mask):
    """Numerators are stored in units of half a positive. Shared near pixels get two controls."""
    values={k:2*mask.ravel()[a].sum(axis=0,dtype=np.int64)for k,a in x.items()}
    assert values['BothH'][0]==values['BothV'][0]
    values['U']=values['Honly']+values['Vonly']+(values['BothH']+values['BothV'])//2
    assert values['U'][0]==values['H'][0]+values['Vonly'][0]
    return values

def predictions(selected):
    import predict_transfer as pt
    from study_models import TAGS
    for j,ids in enumerate(pt.plans('real')):
        if set(ids).isdisjoint(selected):continue
        block=pt.open_block('real',j,ids)['native']
        for i,uid in enumerate(ids):
            if uid in selected:yield uid,dict(zip(TAGS,block[i,:,0]))

def evaluate(with_predictions):
    from study_data import D,rows,Real,table,sha,write_json,palettes,roadside_pairs
    # Geometry is computed without loading a model or reading a prediction.
    audit=D/'audit'
    cv2.setNumThreads(1)
    selected={r['uid']:r for r in rows(audit/'real.csv')
              if r['part']=='audi_check' and r['include']=='1'}
    assert len(selected)==528
    p,names=palettes()['A2D2']
    source=predictions(selected) if with_predictions else ((k,{})for k in selected)
    summary=[];measured=[];fixedgeo=[];fixedcounts=[];start=time.perf_counter()
    with Real()as ds:
        for i,(uid,masks) in enumerate(source):
            row=selected[uid]
            _,ids,*_=ds.pair(row,verify=True)
            road=ids==names.index('RD normal street')
            curb=ids==names.index('Curbstone')
            paint=np.isin(ids,p.paint)
            distance=cv2.distanceTransform((~paint).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
            scales=[(w,round(w*ids.shape[1]/536),False) for w in (10,5)]
            if with_predictions:scales.append((10,10,True))
            for width,r,original in scales:
                x=compare(road,curb,distance>r,r)
                # Verify the deployed operator, including independent axis and native addressing.
                if not with_predictions or original:
                    for a in ('H','V'):
                        masks_a=(road,curb,paint)
                        n,f=roadside_pairs(*(q.T if a=='V' else q for q in masks_a),radius=r)
                        pairs=np.column_stack((n,f))
                        if a=='V':
                            pairs=(pairs%road.shape[0])*road.shape[1]+pairs//road.shape[0]
                        assert np.array_equal(x[a],pairs[np.argsort(pairs[:,0])]),(uid,width,a)
                item=dict(uid=uid,scene=row['cluster'],width=width,r=r)
                size=sizes(x)
                (fixedgeo if original else summary).append(dict(**item,**size))
                for tag,bits in masks.items():
                    mask=np.unpackbits(bits,axis=-1,count=ids.shape[1]).view(bool)
                    assert mask.shape==ids.shape
                    for key,(near,far)in counts(x,mask).items():
                        (fixedcounts if original else measured).append(dict(
                            **item,tag=tag,axis=key,n=size[key],near2=int(near),inner2=int(far)))
            if i%50==0:print(i,round(time.perf_counter()-start,2),flush=True)
    assert len(summary)==1056 and len({s['uid'] for s in summary})==528
    path=audit/'axes.csv'
    if with_predictions:
        def receipt(prefix,geometry,records,source):
            assert [{k:str(v)for k,v in s.items()} for s in geometry]==rows(source)
            assert len(records)==len(geometry)*9*15
            out=io.StringIO()
            w=csv.DictWriter(out,fieldnames=list(records[0]),lineterminator='\n')
            w.writeheader();w.writerows(records)
            f=audit/(prefix+'axis_scores.csv.gz')
            f.write_bytes(gzip.compress(out.getvalue().encode('utf8'),compresslevel=6,mtime=0))
            write_json(audit/(prefix+'axis_check.json'),dict(rows=len(records),sha=sha(f),geometry=sha(source),
                   script=sha(Path(__file__)),lock=sha(D/'scoring_lock.json')))
        receipt('',summary,measured,path)
        fixed=audit/'fixed_axes.csv'
        assert len(fixedgeo)==528
        table(fixed,fixedgeo)
        assert sha(fixed)==sha(D/'standalone/axes10px.csv')
        receipt('fixed_',fixedgeo,fixedcounts,fixed)
    else:
        if path.exists():assert [{k:str(v)for k,v in s.items()}for s in summary]==rows(path)
        else:table(path,summary)
    for w in (10,5):
        pool=[s for s in summary if s['width']==w]
        n={k:sum(q[k]for q in pool)for k in size}
        print(w,n,'new H pairs',n['H4']-n['H'],'vertical only %',100*n['Vonly']/n['U'],
              'bound [pp]',200*(n['H4']-n['H'])/n['H4'],flush=True)
    print('seconds',round(time.perf_counter()-start,2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['coverage','scores'])
    evaluate(p.parse_args().mode=='scores')
