"""Obtain local research reference. Never publish weights or change deployment."""
import urllib.request,hashlib,time,json
from pathlib import Path
D=Path(__file__).resolve().parent
F=D/'private'/'mit-b0'
URL="https://huggingface.co/nvidia/mit-b0/resolve/80983a413c30d36a39c20203974ae7807835e2b4/"
BIN='4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc'
def run():
    F.mkdir(parents=True,exist_ok=True)
    inventory={}
    for f,length in [('preprocessor_config.json',272),('config.json',70043),('pytorch_model.bin',14380029)]:
        p=F/f
        if p.exists(): data=p.read_bytes()
        else:
            for t in range(6):
                try:
                    with urllib.request.urlopen(URL+f,timeout=50) as r: data=r.read(length+1)
                    break
                except OSError:
                    if t==5: raise
                    time.sleep(t+1)
        h=hashlib.sha256(data).hexdigest()
        if len(data)!=length or (f.endswith('.bin') and h!=BIN): raise RuntimeError(f)
        if not p.exists(): p.write_bytes(data)
        inventory[f]=h
        print(f,h)
    (D/'encoder_source.json').write_text(json.dumps(dict(url=URL,sha=inventory),indent=2))
if __name__=='__main__':run()
