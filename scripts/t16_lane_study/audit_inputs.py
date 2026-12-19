"""Verify all labels and identities before opening any study model predictions."""
from __future__ import annotations
from study_data import *
import time, datetime
A=D/'audit'

def sketch(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    thumb=cv2.resize(gray,(16,16),interpolation=cv2.INTER_AREA)
    coarse=cv2.resize(gray,(9,8),interpolation=cv2.INTER_AREA)
    code=int.from_bytes(np.packbits(coarse[:,1:]>coarse[:,:-1]).tobytes(),'big')
    return code,thumb.astype(np.int16)

def similar(index):
    # Preceding image has priority in this *sensitivity* analysis only.
    names=list(index)
    hashes=np.asarray([index[k][0]for k in names],np.uint64)
    thumbs=[index[k][1]for k in names]
    kept=np.ones(len(names),bool);pairs=[]
    for i,uid in enumerate(names):
        if uid.startswith('sim_'):continue
        delta=np.bitwise_count(hashes[:i]^hashes[i])
        for j in np.flatnonzero(delta<=4):
            error=float(np.abs(thumbs[i]-thumbs[j]).mean())
            if error<=3.:
                if kept[j]:kept[i]=False
                pairs.append(dict(first=names[j],later=uid,hamming=int(delta[j]),thumb_mae=error))
    table(A/'near.csv',pairs,['first','later','hamming','thumb_mae'])
    return {k for i,k in enumerate(names)if not kept[i]},pairs

def audit():
    start=time.perf_counter()
    if sha(F)!=H: raise ValueError('wrong RLMD archive')
    src=js(D/'audi_sample.json')
    for f,h in src['sha'].items():
        p=D/'audi_meta'/f if (D/'audi_meta'/f).exists() else D/f
        if sha(p)!=h: raise ValueError(p)
    manifest=js(D/'sim_manifest.json')
    assert manifest['dataset_id']==js(P/'lineage.json')['dataset_id']
    if manifest['combined_sha256']!=js(P/'lineage.json')['input_manifest']['combined_sha256']:
        raise ValueError("wrong simulation archive")
    train=defaultdict(list);dev=defaultdict(list)
    sketches={}
    for i,r in enumerate(manifest['files']):
        f=R/r['path']
        if sha(f)!=r['sha256']:raise ValueError(f)
        with np.load(f,allow_pickle=False)as data:x=data['colour']
        assert x.dtype==np.uint8 and x.shape==(403,536,3)
        key='sim_'+r['split']+str(i)
        (train if r['split']=='train' else dev)[digest(x)].append(r['path'])
        sketches[key]=sketch(x)
    print('source uniques',len(train),len(dev),'intersections',len(set(train)&set(dev)),flush=True)
    assert not set(train)&set(dev)
    sim=[];ordinary_train=[];ordinary_dev=[]
    for obs in simulations():
        r=obs.meta;h=r['rgb_sha']
        if h in train and r['panel']!='dev':ordinary_train.append([r['panel'],r['uid']])
        if h in dev and r['panel']!='dev':ordinary_dev.append([r['panel'],r['uid']])
        sim.append(r)
    assert len({(r['panel'],r['uid']) for r in sim})==len(sim)
    assert Counter(r['panel']for r in sim)=={'dev':161,'ordinary':30,'main':2880,'tiles':256}
    assert len({r['group']for r in sim if r['panel']=='main' and r['strict']})==117
    assert len({r['group']for r in sim if r['panel']=='tiles' and r['strict']})==32
    table(A/'simulation.csv',sim)
    print('simulation cases',len(sim),'overlap train/dev',len(ordinary_train),len(ordinary_dev),flush=True)
    model_inputs=set(train)|set(dev)|{r['rgb_sha'] for r in sim}
    labels=[];seen={};record=[];identical=[];prepared={};ties=[]
    with Real() as ds:
        for i,t in enumerate(real_index()):
            x,y,raw,msha=ds.pair(t,verify=True)
            palette,names=palettes()[t['source']]
            palette._check_ids(y)
            totals=np.bincount(y.ravel(),minlength=256)
            count=palette.counts(totals,np.zeros(256,dtype='int64'))
            uid=t['uid'];part=t['part'];xsha=digest(x);ysha=digest(y)
            include=not part.endswith('_pilot')
            key=View(y.shape)
            a=digest(key.prepare(x))
            b=digest(View(y.shape,stretch=True).prepare(x))
            if {a,b,xsha}&model_inputs:raise ValueError('sim-real collision '+uid)
            if a in prepared:ties.append([prepared[a],uid])
            prepared[a]=uid
            if xsha in seen:
                prev,prior,mask=seen[xsha]
                identical.append([prev,uid,mask==ysha])
                if mask!=ysha or prior!=t['source']:raise ValueError('ambiguous repeated real image '+uid)
                if prior=='RLMD':include=False
            else:seen[xsha]=(uid,t['source'],ysha)
            sketches[uid]=sketch(x)
            truth=count['fn']
            record.append(dict(**t,h=y.shape[0],w=y.shape[1],raw_sha=raw,mask_sha=msha,rgb_sha=xsha,
                   ids_sha=ysha,canvas_sha=a,stretch_sha=b,include=int(include),valid=count['valid'],
                   truth=truth,unknown=int(totals[255]),ignored=count['ignored']))
            label=dict(uid=uid,part=part)
            for j in [*range(55),255]:label['n'+str(j)]=int(totals[j])
            labels.append(label)
            if i%250==0:print(i,round(time.perf_counter()-start,1),flush=True)
    near,duplicate=similar(sketches)
    for r in record:r['near_keep']=int(r['uid'] not in near)
    table(A/'real.csv',record);table(A/'truth.csv',labels)
    vocab={k:dict(paint=list(p.paint),ignore=list(p.ignore),names=names,
                colours=[list(c) for c in p.colours]) for k,(p,names) in palettes().items()}
    write_json(A/'vocab.json',vocab)
    summary={}
    for part in sorted({r['part']for r in record}):
        sub=[r for r in record if r['part']==part]
        q=dict(frames=len(sub),dimensions=dict(Counter(f"{r['w']}x{r['h']}"for r in sub)),
                clusters=len({r['cluster']for r in sub}),zero_target=sum(not r['truth']for r in sub),
                **{k:sum(r[k]for r in sub)for k in ('valid','ignored','truth','unknown','include','near_keep')})
        summary[part]=q
        print(part,q)
    info=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sim_train_unique=len(train),
         sim_dev_unique=len(dev),sim_other_train_collisions=ordinary_train,sim_other_dev_collisions=ordinary_dev,
         sim_real_exact_collisions=0,identical=identical,canvas_duplicates=ties,
         near_pairs=len(duplicate),near_removed=len(near),summary=summary,
         rlmd_local_byte_matches=750,audi_etag_checks=len(src['frames']),sha={p.name:sha(p)for p in [
         A/'simulation.csv',A/'real.csv',A/'truth.csv',A/'vocab.json',A/'near.csv']})
    write_json(A/'report.json',info)
    print('identical',len(identical),'resized duplicates',len(ties),'near pairs',len(duplicate),
          'removed sensitivity',len(near),'elapsed',time.perf_counter()-start)
if __name__=='__main__':audit()
