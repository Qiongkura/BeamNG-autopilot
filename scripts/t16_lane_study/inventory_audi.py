"""Catalogue only front-centre semantic *keys*, before any evaluation."""
import hashlib,json,threading,urllib.parse,time,sys,re
import xml.etree.ElementTree as ET
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
BASE="https://audi-autonomous-driving-dataset.s3.eu-central-1.amazonaws.com/"
D=Path(__file__).resolve().parent
P=D/'audi_meta'
PREFIX="camera_lidar_semantic/"
local=threading.local()
def get(key="",params=None,limit=8388608):
    if not hasattr(local,'s'): local.s=requests.Session()
    for i in range(6):
        try:
            with local.s.get(BASE+urllib.parse.quote(key),params=params,timeout=(15,45)) as res:
                res.raise_for_status()
                if not 0<len(res.content)<=limit: raise ValueError((key,len(res.content)))
                return res.content
        except requests.RequestException as ex:
            print(key,params and params.get('prefix'),type(ex).__name__,i,flush=True)
            if i==5: raise
            time.sleep(i+1)
def keys(prefix):
    params={'list-type':2,'prefix':prefix,'delimiter':'/'}
    while True:
        tree=ET.fromstring(get(params=params))
        for k in tree.iter(): k.tag=k.tag.split('}')[-1]
        for t in tree.findall('CommonPrefixes'): yield dict(key=t.findtext('Prefix'))
        for t in tree.findall('Contents'):
            yield dict(key=t.findtext('Key'),size=int(t.findtext('Size')),etag=t.findtext('ETag').strip('"'))
        if tree.findtext('IsTruncated')=='false': break
        params['continuation-token']=tree.findtext('NextContinuationToken')
        if not params['continuation-token']: raise ValueError('missing token')
def inventory(s):
    output=P/(s+'.json')
    if output.exists():return json.loads(output.read_text())
    sub=PREFIX+s+"/label/"
    data=[]
    for loc in keys(sub):
        if loc['key'].endswith('cam_front_center/'):
            data=[a for a in keys(loc['key']) if a['key'].endswith('.png')]
    data.sort(key=lambda x:x['key'])
    for f in data:
        if not re.fullmatch(s.replace('_','')+r'_label_frontcenter_[0-9]+\.png',Path(f["key"]).name):
            raise ValueError(f)
    print(s,len(data),flush=True)
    output.write_text(json.dumps(data),encoding='utf-8')
    return data
if __name__=="__main__":
    P.mkdir(exist_ok=True)
    for k in ['README-SemSeg.txt','class_list.json','LICENSE']:
        (P/k).write_bytes(get(PREFIX+k))
    seq=sorted(x['key'].split('/')[1]for x in keys(PREFIX) if x['key'].endswith('/'))
    assert len(seq)==23 and all(re.fullmatch(r"\d{8}_\d{6}",s)for s in seq)
    with ThreadPoolExecutor(max_workers=4) as pool:
        counts={s:len(v)for s,v in zip(seq,pool.map(inventory,seq))}
    (P/'scenes.json').write_text(json.dumps(counts,indent=2))
    print(sum(counts.values()),counts)
