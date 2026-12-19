"""Read-only Hugging Face snapshot for local evaluation. No image redistribution."""
import hashlib,time,os,urllib.request,zipfile
from pathlib import Path
D=Path(__file__).resolve().parent
H='1269c85675a04fbb0f48cb48517d2fd8e8f8614b7364146f28355b19dee845c4'
L=1356808912
URL=("https://huggingface.co/datasets/veetinator/Road_Line_Marking_Dataset/resolve/"
     "a1f0fdbcb3f56c0a6cc999c7dbf860d67246bbb0/RLMD_1080p-20250613T030116Z-1-001.zip")
F=D/'private'/'RLMD_1080p.zip'
def check(f):
    if f.stat().st_size!=L: raise ValueError('size')
    h=hashlib.sha256()
    with f.open('rb') as src:
        for b in iter(lambda:src.read(2**20),b''): h.update(b)
    if h.hexdigest()!=H: raise ValueError('LFS SHA')
    with zipfile.ZipFile(f) as z:
        assert len(set(z.namelist()))==len(z.namelist())
        print('verified',f.name,H,len(z.namelist()))
def run():
    F.parent.mkdir(exist_ok=True)
    if F.exists(): check(F);return
    out=F.with_suffix('.partial')
    misses=0
    while (pos:=out.stat().st_size if out.exists() else 0)<L:
        try:
            end=min(L,pos+2**26)-1
            req=urllib.request.Request(URL,headers={"Range":f"bytes={pos}-{end}"})
            with urllib.request.urlopen(req,timeout=70) as r:
                if r.status!=206 or r.headers.get("Content-Range")!=f"bytes {pos}-{end}/{L}":
                    raise ValueError((r.status,r.headers.get("Content-Range")))
                data=r.read(end-pos+1)
                if len(data)!=end-pos+1: raise IOError("short read")
            with out.open('ab') as dest: dest.write(data)
            print(end+1,L,flush=True)
            misses=0
        except OSError as err:
            misses+=1
            print(type(err).__name__,misses)
            if misses>=6: raise
            time.sleep(1+misses)
    check(out)
    os.replace(out,F)
if __name__=="__main__": run()
