"""Count both native masks and the fixed postprocessing stages from saved planes."""
from __future__ import annotations
import os,sys,io,gzip,csv,zipfile,hashlib,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
import predict_transfer as pt
from study_data import D,P,R,js,sha,rows,table,digest,write_json,Real,palettes,curb_pairs,View,np,cv2
from study_models import TAGS,t
from beamng_autopilot.vision.segmentation import Segmenter
from beamng_autopilot.vision.yellow_line_mask import yellow_line_mask
from beamng_autopilot.vision import line_scope
from beamng_autopilot.experiments.labels import match_lane_instances
SMALL=('grid','shape','appearance','yellow')
REAL_STAGES=('native','stretch')+SMALL

class Filter(Segmenter):
    """Mask-only reader of the same single-frame path as the previous manuscript."""
    def __init__(self):
        self.line_road_keep_frac=self.line_road_elongated_frac=self.line_road_ksize=None
        self.post_norm_width=self.lowlight_new_comp_rel=None
        self.line_gate_road='stripped'
        self.post_light_banding=True
        self.temporal_smooth=self.route_is_dirt=self.appearance_gate_rel=False
        self._prev_line=None
        self.before=None
    def _appearance_gate_line(self,line,frame_rgb,road=None,*,rel=None):
        self.before=line.copy()
        return super()._appearance_gate_line(line,frame_rgb,road,rel=rel)

def stages(rgb,planes,add_yellow):
    road,network=planes
    assert network.shape==rgb.shape[:2] and not np.any(road&network)
    gate=Filter()
    _,final=gate._postprocess(rgb,road,network)
    assert gate.before is not None and not np.any(final&~gate.before)
    return network,gate.before,final,final|add_yellow

def restore_real(rgb,native,small):
    v=View(rgb.shape[:2])
    model_rgb=np.ascontiguousarray(v.prepare(rgb)[v.crop])
    yellow=yellow_line_mask(model_rgb).astype(bool)
    for j,tag in enumerate(TAGS):
        packed=np.unpackbits(small[j],axis=-1).view(bool)
        valid=np.ascontiguousarray(packed[(slice(None),*v.crop)])
        masks=stages(model_rgb,valid,yellow)
        z=np.zeros(model_rgb.shape[:2],np.uint8)
        for k,mask in enumerate(masks):z|=mask.astype(np.uint8)<<k
        big=cv2.resize(z,v.original[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
        for stage,a in zip(REAL_STAGES[:2],native[j]):
            yield tag,stage,np.unpackbits(a,axis=-1,count=v.original[1]).view(bool)
        for k,stage in enumerate(SMALL):
            yield tag,stage,(big&(1<<k))>0

def real_counts(job):
    r,rgb,ids,full,grid=job
    p,names=palettes()[r['source']]
    totals=np.bincount(ids.ravel(),minlength=256)
    pairs={w:curb_pairs(ids,w) for w in (10,5)} if r['source']=='A2D2' else {}
    results=[]
    for tag,stage,pred in restore_real(rgb,full,grid):
        hits=np.bincount(ids[pred],minlength=256)
        c=p.counts(totals,hits)
        if c['valid']!=int(r['valid']) or c['tp']+c['fn']!=int(r['truth']):
            raise ValueError(r['uid'])
        row=dict(uid=r['uid'],tag=tag,stage=stage,**c)
        for w in (10,5):
            counts=[0]*4
            if w in pairs:
                a,b=pairs[w];flat=pred.ravel()
                u,v=flat[a],flat[b]
                counts=[len(a),int(u.sum()),int(v.sum()),int((u&v).sum())]
            for name,n in zip(('pairs','near','inner','both'),counts):
                row[name+str(w)]=n
        for k in [*range(55),255]:row['p'+str(k)]=int(hits[k])
        results.append(row)
    return results

class Support:
    def __init__(self,it):
        self.valid=it.valid
        self.gt=it.gt&it.valid
        self.n=int(it.valid.sum())
        self.y=int(self.gt.sum())
        self.ignore=it.valid.size-self.n
        self.neg=it.valid&~it.gt
        self.band={}
        self.refs=[];self.refkey=[]
        self.area={}
        edge=it.edge&it.valid
        if edge.any():
            dist=cv2.distanceTransform((~edge).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
            for w in (2,5,10):
                inds=np.flatnonzero(self.neg&(dist<=w))
                self.band[w]=inds
        if it.meta['panel']in ('main','tiles'):
            white=it.left if int(it.meta['left_white']) else ~it.left
            for k,m in [('white',white),('yellow',~white)]:
                idx=np.flatnonzero(m&self.gt)
                if len(idx):
                    self.refs.append(idx);self.refkey.append(k)
        self.dev=it.meta['panel']=='dev'
    def count(self,mask):
        on=mask&self.valid
        tp=int(np.count_nonzero(on&self.gt))
        fp=int(np.count_nonzero(on))-tp
        res=dict(tp=tp,fp=fp,fn=self.y-tp,tn=self.n-self.y-fp,valid=self.n,ignored=self.ignore)
        flat=on.ravel()
        for r in (2,5,10):
            z=self.band.get(r)
            res['band'+str(r)]=len(z) if z is not None else 0
            res['bad'+str(r)]=int(np.count_nonzero(flat[z])) if z is not None else 0
        for name in ('white','yellow'):
            for suffix in ('_gt','_tp','_match'):res[name+suffix]=0
        if self.dev:
            res['objects']=''
            for k in (30,50,70):
                for v in ('itp','ifp','ifn'):res[v+str(k)]=''
            return res
        cc=flat_ix=np.empty(0,dtype=int)
        sizes=np.empty(0,dtype=np.int64)
        if tp+fp>0:
            n,labels,stats,_=cv2.connectedComponentsWithStats(on.astype(np.uint8),connectivity=8)
            cc=np.flatnonzero((stats[1:,cv2.CC_STAT_AREA]>=30)&(stats[1:,cv2.CC_STAT_HEIGHT]>=12))+1
            sizes=stats[cc,cv2.CC_STAT_AREA].astype(np.int64)
            flat_ix=labels.ravel()
        res['objects']=len(cc)
        matrix=np.empty((len(self.refs),len(cc)),float)
        for i,(name,idx) in enumerate(zip(self.refkey,self.refs)):
            res[name+'_gt']=len(idx)
            res[name+'_tp']=int(np.count_nonzero(flat[idx]))
            if len(cc):
                intersection=np.bincount(flat_ix[idx],minlength=n)[cc]
                matrix[i]=intersection/(sizes+len(idx)-intersection)
        for k in (30,50,70):
            m=match_lane_instances(matrix,threshold=k/100.)
            for v in ('tp','fp','fn'):res['i'+v+str(k)]=m[v]
            if k==50:
                for i,_ in m['matches']:res[self.refkey[i]+'_match']=1
        return res

def sim_counts(job):
    obs,small=job
    uid=obs.meta['panel']+':'+obs.meta['uid']
    rgb=obs.x
    add=yellow_line_mask(rgb).astype(bool)
    sup=Support(obs)
    out=[];cache={}
    for j,tag in enumerate(TAGS):
        grid=np.unpackbits(small[j],axis=-1).view(bool)
        for stage,pred in zip(SMALL,stages(rgb,grid,add)):
            token=np.packbits(pred).tobytes()
            if token not in cache:cache[token]=sup.count(pred)
            out.append(dict(key=uid,tag=tag,stage=stage,**cache[token]))
    return out

def run(kind):
    stamp=pt.identity()
    assert line_scope.appearance_gate_enabled() and line_scope.dilate_px()==0
    summary=[];out=D/'counts'/kind
    out.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter()
    expected=list(pt.plans(kind))
    if kind=='real':
        realid={r['uid']:r for r in rows(D/'audit/real.csv')}
        scorer=real_counts
    else:
        it=pt.sim_slices();scorer=sim_counts
    with ThreadPoolExecutor(max_workers=4)as pool, Real()as ds:
        for j,ids in enumerate(expected):
            f=out/f'{j:04d}.csv.gz'
            rec=out/f'{j:04d}.json'
            block=pt.archive(kind,j)
            psha=pt.verify_block(block,ids,TAGS,stamp)['sha']
            batch=None if kind=='real' else next(it)
            if f.exists() and rec.exists():
                info=js(rec)
                if info['stamp']!=stamp or info['source']!=psha or info['sha']!=sha(f):raise ValueError(f)
            else:
                ar=pt.open_block(kind,j,ids)
                jobs=[]
                for b,uid in enumerate(ids):
                    if kind=='real':
                        item=realid[uid];x,y,*_=ds.pair(item)
                        jobs.append((item,x,y,ar['native'][b],ar['small'][b]))
                    else:jobs.append((batch[b],ar['small'][b]))
                results=[r for per in pool.map(scorer,jobs) for r in per]
                assert len(results)==len(ids)*len(TAGS)*(6 if kind=='real' else 4)
                tmp=f.with_suffix('.tmp')
                with tmp.open('wb')as stream,gzip.GzipFile(filename='',mode='wb',compresslevel=3,fileobj=stream,mtime=0)as gz,io.TextIOWrapper(gz,encoding='utf8',newline='')as s:
                    w=csv.DictWriter(s,fieldnames=results[0],lineterminator='\n')
                    w.writeheader();w.writerows(results)
                os.replace(tmp,f)
                info=dict(part=j,sha=sha(f),source=psha,stamp=stamp,rows=len(results),n=len(ids))
                write_json(rec,info)
            summary.append(info)
            if j%10==0:t.log('scored',kind,j+1,len(expected),round(time.perf_counter()-t0,1))
    table(D/'audit'/('counts_'+kind+'.csv'),summary)
    t.log(kind,'complete',len(summary),sum(r['rows']for r in summary),round(time.perf_counter()-t0,1))

if __name__=='__main__':
    assert sys.argv[1:] in (['sim'],['real'],['sim','real'])
    for mode in sys.argv[1:]:run(mode)
