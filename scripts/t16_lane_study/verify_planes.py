"""Independent count paths. Reopen packed network masks for every primary case and seed."""
from __future__ import annotations
from study_data import *
from study_models import TAGS
from check_stages import independent
import predict_transfer as pt
import gzip,time
A=D/'audit'
def per(kind,j):
    f=D/'counts'/kind/f'{j:04d}.csv.gz'
    m=js(f.parent/f'{j:04d}.json')
    if m['sha']!=sha(f) or m['stamp']!=sha(D/'scoring_lock.json'):raise ValueError(f)
    key='uid'if kind=='real' else 'key'
    with gzip.open(f,'rt',encoding='utf8')as h:
        a={(t[key],t['tag'],t['stage']):t for t in csv.DictReader(h)}
    assert len(a)==m['rows']
    return a

def count_bits(mask):return int(np.bitwise_count(mask).sum())
def pixel_recheck(block,truth,valid):
    # Boolean identities expressed on packed bytes independently from the main histograms.
    truth_bytes=np.packbits(truth&valid,axis=-1)
    good=np.packbits(valid,axis=-1)
    pos=count_bits(truth_bytes);n=count_bits(good)
    for row,packed in block:
        tp=count_bits(packed&truth_bytes)
        fp=count_bits(packed&good)-tp
        expected=[tp,fp,pos-tp,n-pos-fp,n,valid.size-n]
        if expected!=[int(row[x])for x in ('tp','fp','fn','tn','valid','ignored')]:
            raise ValueError((row.get('uid',row.get('key')),row['tag'],row['stage'],expected))
        yield row

def verify_sim():
    counts=0;spot=0;bands=0
    ix=0;expected=list(pt.plans('sim'))
    for j,batch in enumerate(pt.sim_slices()):
        ids=expected[j]
        grid=pt.open_block('sim',j,ids)['small']
        data=per('sim',j)
        for k,obs in enumerate(batch):
            key=ids[k];g=grid[k]
            assert not np.any(g[:,0]&g[:,1])
            masks=[(data[key,tag,'grid'],g[q,1])for q,tag in enumerate(TAGS)]
            counts+=sum(1 for _ in pixel_recheck(masks,obs.gt,obs.valid))
            ref=obs.edge&obs.valid
            if ref.any():
                # A disk convolution realizes the integer-grid Euclidean <= 10 band.
                a,b=np.ogrid[-10:11,-10:11]
                kernel=((a*a+b*b)<=100).astype(np.uint8)
                band=cv2.dilate(ref.astype(np.uint8),kernel).astype(bool)&obs.valid&~obs.gt
                support=int(np.count_nonzero(band));packed=np.packbits(band,axis=-1)
                for row,bits in masks:
                    assert int(row['band10'])==support and int(row['bad10'])==count_bits(packed&bits)
                    bands+=1
            else:assert all(int(r['band10'])==0 for r,m in masks)
            if ix%31==0:
                for row,bits in masks:
                    direct=independent(obs,np.unpackbits(bits,axis=-1).view(bool))
                    for q,value in direct.items():assert int(row[q])==value,(key,q)
                    spot+=1
            ix+=1
        if j%80==0:print('sim',j,counts,spot,flush=True)
    assert ix==3327 and counts==ix*len(TAGS)
    return dict(sim_rows=counts,independent_bands=bands,direct_scores=spot,frames=ix)

def manual_pairs(y,width):
    # Use a per-transition scan and a Euclidean disk exclusion, independent of distanceTransform.
    palette,names=palettes()['A2D2']
    r=round(width*y.shape[1]/536)
    paint=np.isin(y,palette.paint)
    road=y==names.index('RD normal street')
    curb=y==names.index('Curbstone')
    a,b=np.ogrid[-r:r+1,-r:r+1]
    excluded=cv2.dilate(paint.astype(np.uint8),((a*a+b*b)<=r*r).astype('uint8')).astype(bool)
    blocks=[]
    for left in (True,False):
        L=curb[:,:-1]&road[:,1:] if left else road[:,:-1]&curb[:,1:]
        step=1 if left else -1
        for i,j in zip(*np.nonzero(L)):
            start=j+int(left)
            end=start
            while 0<=end<road.shape[1] and road[i,end]:end+=step
            dual=0<=end<road.shape[1] and curb[i,end]
            if abs(end-start)<(6 if dual else 3)*r:continue
            l=start+step*np.arange(r)
            q=l+step*(2*r)
            ok=~(excluded[i,l]|excluded[i,q])
            blocks.extend(zip(i*road.shape[1]+l[ok],i*road.shape[1]+q[ok]))
    return sorted(blocks)

def verify_real():
    vocab=js(A/'vocab.json')
    ids={r['uid']:r for r in rows(A/'real.csv')if r['include']=='1'}
    n=spot=0;seen=set();pcheck=0
    with Real()as ds:
        for j,uids in enumerate(pt.plans('real')):
            grid=pt.open_block('real',j,uids)['native']
            data=per('real',j)
            for b,uid in enumerate(uids):
                r=ids[uid];_,y,*_=ds.pair(r,verify=True)
                v=vocab[r['source']];names=v['names']
                positive=[4,5,7,8,9,10]if r['source']=='RLMD' else [names.index('Solid line'),names.index('Dashed line')]
                forbidden=[255] if r['source']=='RLMD' else [255,names.index('Rain dirt'),names.index('Blurred area')]
                gt=np.isin(y,positive);valid=~np.isin(y,forbidden)
                block=[(data[uid,tag,stage],grid[b,k,index])for k,tag in enumerate(TAGS)
                         for index,stage in enumerate(('native','stretch'))]
                n+=sum(1 for _ in pixel_recheck(block,gt,valid))
                if r['source']=='A2D2':
                    for width in (10,5):
                        a,c=curb_pairs(y,width)
                        if r['cluster'] not in seen:
                            assert sorted(zip(a,c))==manual_pairs(y,width),(r['cluster'],width)
                            spot+=1
                        assert len(a)==len(c)==len(set(a).union(c))//2
                        for row,mask in block:
                            # Bit addressing from the packed prediction, no full-image unpack.
                            def at(loc):
                                v=mask[loc//y.shape[1],(loc%y.shape[1])//8]
                                return (v>>(7-(loc%y.shape[1])%8))&1
                            near,inner=at(a),at(c)
                            assert [int(row[k+str(width)])for k in ('pairs','near','inner','both')]==[
                                   len(a),int(near.sum()),int(inner.sum()),int((near&inner).sum())]
                            pcheck+=1
                    seen.add(r['cluster'])
            if j%50==0:print('real',j,n,spot,pcheck,flush=True)
    assert n==len(ids)*len(TAGS)*2 and spot==44 and pcheck==528*len(TAGS)*4
    return dict(images=len(ids),real_rows=n,audi_clusters=len(seen),pair_geometry=spot,pair_predictions=pcheck)

if __name__=='__main__':
    begin=time.perf_counter()
    total=dict(sim=verify_sim(),real=verify_real(),elapsed=time.perf_counter()-begin)
    write_json(A/'verified_pixels.json',total)
    print(total)
