"""Lock exact scene sample, then download only paired front views via HTTPS."""
from inventory_audi import *
import os,shutil,datetime
dest=D/'private'/'audi'
def sha(data): return hashlib.sha256(data).hexdigest()
def sample():
    scenes=json.loads((P/'scenes.json').read_text())
    assert len(scenes)==23 and sum(scenes.values())==31448
    keep=[]
    for j,(s,n) in enumerate(sorted(scenes.items())):
        items=json.loads((P/(s+'.json')).read_text())
        k=8 if j==0 else 24
        assert len(items)==n>=k
        for i in range(k):
            r=((2*i+1)*n)//(2*k)
            item=items[r]
            y=item['key']
            x=y.replace('/label/','/camera/').replace('_label_','_camera_')
            keep.append(dict(scene=s,role='pilot' if j==0 else 'check',uid=Path(x).stem,
                             rank=r,eligible=n,rgb=x,mask=y,mask_size=item['size'],
                             mask_etag=item['etag']))
    assert len(set(row['uid']for row in keep))==536
    f=D/"audi_sample.json"
    data=dict(base=BASE,sha={x.name:sha(x.read_bytes())for x in sorted(P.glob('*.json'))+
         [D/'SAMPLE.md',D/'inventory_audi.py',Path(__file__),D/'fetch_full.py',D/'rlmd_remote.json']},
         frames=keep)
    if f.exists():
        lock=json.loads(f.read_text())
        lock.pop("locked")
        if lock!=data: raise ValueError('sampling lock changed')
    else:
        data['locked']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        with f.open('x')as h:json.dump(data,h,ensure_ascii=True,indent=2)
    print('locked',sha(f.read_bytes()),len(keep))
    return keep
def fetch(rec):
    sizes=[]
    for key in ('mask','rgb'):
        path=dest/Path(rec[key]).name
        if not path.exists():
            if shutil.disk_usage(D).free<2350000000: raise RuntimeError("insufficient free disk")
            img=get(rec[key])
            if not img.startswith(b'\x89PNG\r\n\x1a\n') or not img.endswith(b'IEND\xaeB`\x82'):
                raise ValueError(path)
            if key=='mask' and len(img)!=rec["mask_size"]: raise ValueError(path)
            temp=path.with_suffix(".part")
            temp.write_bytes(img)
            os.replace(temp,path)
        sizes.append(path.stat().st_size)
    return sum(sizes)
def main():
    dest.mkdir(exist_ok=True,parents=True)
    frames=sample()
    if '--lock-only' in sys.argv:return
    ok=0;size=0;errors=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks=[pool.submit(fetch,r) for r in frames]
        for i,(task,r) in enumerate(zip(tasks,frames)):
            try:
                size+=task.result()
            except (ValueError,requests.RequestException) as ex:
                errors.append(r['uid'])
                print('failed',r['uid'],type(ex).__name__,flush=True)
                continue
            ok+=1
            if ok%12==0 or ok<=2:print("downloaded",ok,size,flush=True)
    print('final',ok,size,'missing',errors)
    if errors or ok!=len(frames):raise RuntimeError('retry missing keys')
if __name__=='__main__':main()
