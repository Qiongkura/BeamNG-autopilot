"""Batched logits -> replayable bit planes. No thresholds selected from outcomes."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import argparse, io, os, time
from study_models import t, TAGS, inputs, scores, load_network, torch
from study_data import (D,P,sha,digest,rows,js,write_json,table,simulations,View,Real,
                        np,zipfile,cv2)
B=8
def slices(records):
    pack=[]
    for row in records:
        if pack and (len(pack)==B or (pack[-1]['h'],pack[-1]['w'])!=(row['h'],row['w'])):
            yield pack;pack=[]
        pack.append(row)
    if pack:yield pack
def sim_slices():
    obs=iter(simulations())
    expected=rows(D/'audit/simulation.csv')
    for i in range(0,len(expected),B):
        items=[next(obs) for _ in expected[i:i+B]]
        if [{k:str(v)for k,v in it.meta.items()}for it in items]!=expected[i:i+B]:
            raise ValueError('different simulation batch '+str(i))
        yield items
    if next(obs,None) is not None:raise ValueError('extra simulation record')
def plans(kind):
    if kind=='real':
        data=[r for r in rows(D/'audit/real.csv')if r['include']=='1']
        for batch in slices(data):yield [r['uid']for r in batch]
    else:
        data=rows(D/'audit/simulation.csv')
        for i in range(0,len(data),B):yield [r['panel']+':'+r['uid']for r in data[i:i+B]]
def batches(kind):
    if kind=='real':
        data=[r for r in rows(D/'audit/real.csv')if r['include']=='1']
        with Real() as ds:
            for rec in slices(data):
                ids=[];packed=[]
                for row in rec:
                    rgb,_,_,_=ds.pair(row)
                    ids.append(row['uid'])
                    v=View(rgb.shape[:2])
                    primary=v.prepare(rgb)
                    stretch=View(rgb.shape[:2],stretch=True).prepare(rgb)
                    if digest(primary)!=row['canvas_sha'] or digest(stretch)!=row['stretch_sha']:
                        raise ValueError('unexpected input '+row['uid'])
                    packed.append((primary,stretch))
                yield ids,packed,v
    else:
        for cases in sim_slices():
            yield [a.meta['panel']+':'+a.meta['uid']for a in cases],[(a.x,)for a in cases],None

def encode_one(canvas,views,tag):
    i,primary=canvas[0],views[0]
    if not np.isfinite(i).all():raise ValueError('non-finite full logits '+tag)
    # Strict comparison for line, lowest-index tie for road.
    line=(i[:,:,2]>i[:,:,1])&(i[:,:,2]>i[:,:,0])
    road=(i[:,:,1]>i[:,:,0])&~line
    small=np.packbits(np.stack((road,line)),axis=-1)
    if primary is None:return small,None,None
    native=np.stack([np.packbits(v.paint_mask(z),axis=-1) for z,v in zip(canvas,views)])
    return small,native,[digest(z)for z in canvas]

def save_block(path,planes,meta):
    temp=path.with_suffix('.part')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1)as out:
        for key,a in planes.items():
            data=io.BytesIO();np.save(data,a,allow_pickle=False)
            out.writestr(key+'.npy',data.getvalue())
    os.replace(temp,path)
    write_json(path.with_suffix('.json'),dict(**meta,sha=sha(path),size=path.stat().st_size))
def identity():
    lock=D/'scoring_lock.json'
    record=js(lock)
    for k,h in record['sha'].items():
        if sha(D/k)!=h:raise ValueError(k)
    return sha(lock)
def archive(kind,j):
    return D/'planes'/kind/f'block_{j:04d}.npz'
def verify_block(path,ids,tags,stamp):
    record=js(path.with_suffix('.json'))
    if (record['ids']!=ids or record['tags']!=tags or record['stamp']!=stamp
            or record['sha']!=sha(path)):raise ValueError(path)
    return record
def open_block(kind,j,ids):
    p=archive(kind,j);verify_block(p,ids,TAGS,sha(D/'scoring_lock.json'))
    with np.load(p,allow_pickle=False)as ar:planes={k:ar[k]for k in ar.files}
    assert planes['small'].shape==(len(ids),len(TAGS),2,403,67)
    return planes
@torch.inference_mode()
def infer(models,views,data,pool):
    xs=[inputs(images)for images in zip(*data)]
    small=np.empty((len(data),len(models),2,403,67),np.uint8)
    if views[0] is not None:
        h,w=views[0].original
        native=np.empty((len(data),len(models),2,h,(w+7)//8),np.uint8)
        hashes=np.empty((len(data),len(models),2),dtype='S64')
    pending=deque()
    def finish(job):
        j,tasks=job
        for k,f in enumerate(tasks):
            grid,full,sha_list=f.result()
            small[k,j]=grid
            if full is not None:native[k,j]=full;hashes[k,j]=sha_list
    for j,(tag,net) in enumerate(models.items()):
        raw=[scores(net,x)for x in xs]
        tasks=[pool.submit(encode_one,case,views,tag)for case in zip(*raw)]
        pending.append((j,tasks))
        if len(pending)>=3:finish(pending.popleft())
    while pending:finish(pending.popleft())
    if views[0] is None:return dict(small=small)
    return dict(small=small,native=native,logits_sha=hashes)

def pilot(models):
    data=[r for r in rows(D/'audit/real.csv') if r['part'].endswith('_pilot')]
    assert len(data)==18
    cases=[]
    with Real()as ds,ThreadPoolExecutor(max_workers=3)as pool:
        for batch in slices(data):
            x=[ds.pair(r)[0] for r in batch]
            views=[View(x[0].shape[:2],stretch=k)for k in (False,True)]
            prepared=[tuple(v.prepare(img)for v in views)for img in x]
            arrays=infer(models,views,prepared,pool)
            with torch.inference_mode():
                for j,(tag,net)in enumerate(models.items()):
                    for c,v in enumerate(views):
                        z=scores(net,inputs([p[c]for p in prepared]))
                        for k,r in enumerate(batch):
                            assert digest(z[k])==arrays["logits_sha"][k,j,c].decode()
                            raw=cv2.resize(z[k][v.crop],v.original[::-1],interpolation=cv2.INTER_LINEAR)
                            pred=raw.argmax(-1)==2
                            assert np.array_equal(np.packbits(pred,axis=-1),arrays['native'][k,j,c])
                            if c==0:
                                ids=z[k].argmax(-1)
                                assert np.array_equal(np.packbits(np.stack([ids==1,ids==2]),axis=-1),arrays["small"][k,j])
            cases.extend(r['uid'] for r in batch)
    print('reserved pilot identities and complete three-score argmax verified',len(cases),len(models))
    write_json(D/'audit'/'pilot.json',dict(cases=cases,tags=list(models),transforms=2,
     checked=len(models)*len(cases)*2,script=sha(D/'predict_transfer.py')))

def run(kind,models,stamp):
    started=time.perf_counter();n=0;parts=[]
    (D/'planes'/kind).mkdir(exist_ok=True,parents=True)
    expected=list(plans(kind))
    with ThreadPoolExecutor(max_workers=4)as pool, ThreadPoolExecutor(max_workers=1)as writer:
        future=None
        for j,(ids,data,v)in enumerate(batches(kind)):
            path=archive(kind,j)
            assert ids==expected[j]
            n+=len(ids)
            if path.exists() and path.with_suffix('.json').exists():
                verify_block(path,ids,list(models),stamp)
                continue
            views=[v,View(v.original,stretch=True)] if v else [None]
            arrays=infer(models,views,data,pool)
            if future:future.result()
            future=writer.submit(save_block,path,arrays,dict(ids=ids,tags=list(models),stamp=stamp))
            if j%10==0:t.log(kind,j+1,len(expected),n,'seconds',round(time.perf_counter()-started,2))
        if future:future.result()
    assert n==sum(map(len,expected))
    for j,ids in enumerate(expected):
        path=archive(kind,j)
        meta=verify_block(path,ids,list(models),stamp)
        parts.append(dict(block=j,frames=len(ids),size=meta['size'],sha=meta['sha'],receipt=sha(path.with_suffix('.json'))))
    table(D/'audit'/('blocks_'+kind+'.csv'),parts)
    t.log(kind,'complete',n,len(parts),round(time.perf_counter()-started,1))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['pilot','sim','real','complete'])
    mode=parser.parse_args().mode
    t.configure()
    stamp=identity() if mode!='pilot' else None
    models={tag:load_network(tag)for tag in TAGS}
    t.log('ready',len(models),list(models))
    if mode=='pilot':pilot(models)
    if mode in ('sim','complete'):run('sim',models,stamp)
    if mode in ('real','complete'):run('real',models,stamp)
