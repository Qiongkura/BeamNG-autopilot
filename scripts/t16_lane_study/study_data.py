"""Source adapters and identities. Readers only, with no imports from training."""
from __future__ import annotations
import csv, io, hashlib, json, zlib, os, sys, zipfile
from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
from collections import Counter, defaultdict
D=Path(__file__).resolve().parent
R=Path(os.environ.get('T16_REPO',D.parent.parent/'beamng-autopilot')).resolve()
P=Path(os.environ.get('T16_P34',D.parent/'t16_p34_20261219')).resolve()
OLD=D.parent/'t16_p012_20261219'
L=R/'data/real_datasets/rlmd'
sys.path[:0]=[str(R),str(P)]
import cv2,numpy as np
from beamng_autopilot.experiments.labels import (PaintPalette, LaneView as View, RLMD_PAINT, A2D2_PAINT,
          A2D2_IGNORE,IGNORE as UNKNOWN,roadside_pairs)
from fetch_full import F,H
cv2.setNumThreads(1)
def digest(data):return hashlib.sha256(data).hexdigest()
def sha(p):
    m=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):m.update(b)
    return m.hexdigest()
def js(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def write_json(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding="utf-8")
    os.replace(tmp,p)
def rows(f):
    with f.open(encoding='utf-8-sig',newline="") as stream:return list(csv.DictReader(stream))
def table(f,data,fields=None):
    data=list(data)
    if not data and not fields: raise ValueError(f)
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix(f.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=fields or list(data[0]),lineterminator="\n")
        w.writeheader();w.writerows(data)
    os.replace(tmp,f)

@lru_cache(maxsize=1)
def palettes():
    labels=list(csv.reader((L/'rlmd.csv').read_text(encoding="utf-8-sig").splitlines()))
    assert [int(t[0])for t in labels]==list(range(25))
    rn=[t[1]for t in labels]
    assert [rn[i]for i in RLMD_PAINT]==['solid single white','solid single yellow',
        'solid double white','solid double yellow','dashed single white','dashed single yellow']
    rl=PaintPalette(tuple(tuple(map(int,t[2:]))for t in labels),RLMD_PAINT)
    audi=js(D/'audi_meta/class_list.json')
    an=list(audi.values())
    assert len(an)==len(set(an))==55
    ap=PaintPalette(tuple(tuple(bytes.fromhex(k[1:])) for k in audi),
        tuple(map(an.index,A2D2_PAINT)),tuple(map(an.index,A2D2_IGNORE)))
    return {'RLMD':(rl,rn),'A2D2':(ap,an)}

def real_index():
    local={f.stem:f.parent.name for sp in ('train','val') for f in (L/'images'/sp).glob('*.jpg')}
    assert len(local)==750
    m=js(D/'rlmd_remote.json')
    order={'rlmd_pilot':0,'rlmd_main':1,'rlmd_day':2,'rlmd_more':3}
    rl=[]
    for k in sorted(m['entries']):
        if '/images/' not in k:continue
        name,split=Path(k).stem,Path(k).parent.name
        mk=k.replace('/images/','/labels/').replace('.jpg','.png')
        assert mk in m['entries'] and split in ('train','val')
        if name in local:
            assert local[name]==split
            role='rlmd_main' if name.isdigit() else ('rlmd_pilot' if name.startswith('day_1_') else 'rlmd_day')
        else:
            assert name.isdigit()
            role='rlmd_more'
        group='idx_%02d'%(int(name)//1000) if name.isdigit() else name.rpartition('_')[0]
        rl.append(dict(source='RLMD',uid='r_'+name,part=role,split=split,cluster=group,rgb=k,mask=mk))
    assert len(set(t['uid']for t in rl))==2137
    assert Counter(t['part']for t in rl)=={'rlmd_pilot':10,'rlmd_main':700,'rlmd_more':1387,'rlmd_day':40}
    au=[]
    for f in js(D/'audi_sample.json')['frames']:
        au.append(dict(source='A2D2',uid='a_'+f['uid'],part='audi_'+f['role'],
                       split='front_center',cluster=f['scene'],rgb=f['rgb'],mask=f['mask']))
    assert Counter(e['part']for e in au)=={'audi_check':528,'audi_pilot':8}
    return sorted(rl,key=lambda e:(order[e['part']],e['uid']))+au

def decode(buf,*,photo):
    mode=cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION if photo else cv2.IMREAD_UNCHANGED
    bgr=cv2.imdecode(np.frombuffer(buf,np.uint8),mode)
    if bgr is None or bgr.dtype!=np.uint8 or bgr.ndim!=3:
        raise ValueError('missing or malformed image')
    if not photo and bgr.shape[2]==4:
        if not np.all(bgr[:,:,3]==255):
            raise ValueError('non-opaque semantic mask')
        return cv2.cvtColor(bgr,cv2.COLOR_BGRA2RGB)
    if bgr.shape[2]!=3:
        raise ValueError('unexpected channel count')
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
class Real:
    def __init__(self):
        self.z=zipfile.ZipFile(F)
        assert len(self.z.infolist())==4275 and set(self.z.namelist())==set(js(D/'rlmd_remote.json')['entries'])
        assert self.z.read('RLMD_1080p/rlmd.csv')==(L/'rlmd.csv').read_bytes()
        self.audi={t["mask"]:t for t in js(D/'audi_sample.json')['frames']}
    def __enter__(self):return self
    def __exit__(self,*args):self.z.close()
    def pair(self,r,verify=False):
        if r['source']=='RLMD':
            x,y=[self.z.read(r[k]) for k in ('rgb','mask')]
            if verify and r['part']!='rlmd_more':
                for field,b in [('rgb',x),('mask',y)]:
                    if (L/Path(r[field]).relative_to('RLMD_1080p')).read_bytes()!=b:
                        raise ValueError('local/mirror conflict '+r['uid'])
        else:
            x,y=[(D/'private/audi'/Path(r[k]).name).read_bytes() for k in ('rgb','mask')]
            if verify:
                item=self.audi[r['mask']]
                assert item["rgb"]==r["rgb"] and len(y)==item['mask_size']
                assert hashlib.md5(y,usedforsecurity=False).hexdigest()==item["mask_etag"]
        rgb,mask=decode(x,photo=True),decode(y,photo=False)
        if rgb.shape!=mask.shape: raise ValueError((r['uid'],rgb.shape,mask.shape))
        ids=palettes()[r['source']][0].decode(mask)
        if 'raw_sha' in r:
            if digest(x)!=r['raw_sha'] or digest(y)!=r['mask_sha'] or digest(rgb)!=r['rgb_sha'] or digest(ids)!=r['ids_sha']:
                raise ValueError(r['uid'])
        return rgb,ids,digest(x),digest(y)

def curb_pairs(ids,width=10):
    p,names=palettes()['A2D2']
    radius=round(width*ids.shape[1]/536)
    return roadside_pairs(ids==names.index('RD normal street'),ids==names.index('Curbstone'),
                          np.isin(ids,p.paint),radius=radius)

@dataclass
class Sim:
    meta:dict
    x:np.ndarray
    gt:np.ndarray
    valid:np.ndarray
    edge:np.ndarray
    left:np.ndarray
    seam:np.ndarray
    active:np.ndarray

def sim_item(panel,uid,x,gt,valid,*,site,group='',gap='',st='',condition='clean',
             strict='',usable='',white='',edge=None,left=None,seam=None,active=None):
    assert x.shape==(403,536,3) and x.dtype==np.uint8
    masks=[a if a is not None else np.zeros(x.shape[:2],bool) for a in (gt,valid,edge,left,seam,active)]
    assert all(a.shape==x.shape[:2] and a.dtype==bool for a in masks)
    h=hashlib.sha256()
    for v in masks:h.update(np.ascontiguousarray(v))
    meta=dict(panel=panel,uid=uid,group=group,site=site,gap=gap,state=st,
              condition=condition,strict=strict,usable=usable,left_white=white,
              rgb_sha=digest(np.ascontiguousarray(x)),masks_sha=h.hexdigest())
    return Sim(meta,x,*masks)

def simulations():
    from sim_archive import events, frame, group_id, paths
    for f in js(D/'sim_manifest.json')['files']:
        if f['split']!='val':continue
        p=R/f['path'];assert sha(p)==f['sha256']
        with np.load(p,allow_pickle=False)as a:x,y=a['colour'],a['label']
        yield sim_item('dev',p.parent.name+'_'+p.stem,x,y==2,y!=255,site=p.parent.name)
    for r,x,edge in paths():
        yield sim_item('ordinary',r['id'],x,np.zeros_like(edge),np.ones_like(edge),site=r['road'],edge=edge)
    for panel,base in [('main',P/'main2'),('tiles',P/'tiles')]:
        raw=events(base);spec=next(t['spec']for t in raw if t['event']=='scene')
        groups={e['group']:e for e in rows(base/'groups.csv')}
        if panel=='main': records=rows(P/'inputs/manifest.csv')
        else:
            records=[]
            old={r['uid']:r for r in rows(base/'masks/42/run.csv')}
            for t in raw:
                if t['event']!='frame' or t['k']>=9 or t['state']=='bare':continue
                group=group_id(t);uid=group+'_'+t['state']
                assert old[uid]['source']==t['fn'] and old[uid]['rgb_sha']==t['rgb_sha']
                records.append(dict(group=group,uid=uid,state=t['state'][:2],rgb_sha=t['rgb_sha'],
                      condition='cast' if t['state'].endswith('h') else 'clean',ev=t))
            assert len(records)==256
        last=None
        for r in sorted(records,key=lambda q:q['uid']):
            g=r['group'];item=groups[g];uid=r['uid']
            white=int(spec[int(item['site'])]['colors'][0]=='p34White')
            if g!=last:
                with np.load(base/'audit'/(g+'.npz'),allow_pickle=False)as a:
                    edge,left=a['edge'],a['left']
                    seam=a['seam'] if panel=='main' else None
                last=g
            if panel=='main':
                f=P/'inputs'/(uid+'.npz')
                if sha(f)!=r['array_sha']:raise ValueError(f)
                with np.load(f,allow_pickle=False)as a:
                    x,gt,valid,active=a['rgb'],a['gt'],a['valid'],a['active']
            else:
                x,gt,_=frame(base,r['ev']);valid=np.ones_like(gt);active=None
            one=sim_item(panel,uid,x,gt,valid,site=item['site'],group=g,gap=item['gap'],
                    st=r['state'],condition=r['condition'],strict=int(item['strict']=='True'),
                    usable=int(item['valid']=='True'),white=white,edge=edge,left=left,seam=seam,active=active)
            if one.meta['rgb_sha']!=r['rgb_sha']:raise ValueError(uid)
            yield one
