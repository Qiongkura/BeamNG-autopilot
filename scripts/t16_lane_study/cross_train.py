"""Paired simulations-only reference runs for manuscript 1. Never deploy."""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, sys, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
D = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("T16_REPO", D.parent.parent / "beamng-autopilot")).resolve()
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import m5_native536_3seed_train as old
from m5_train_seg import _augment, median_freq_weights
from beamng_autopilot.vision.segmentation import SegUNet
from beamng_autopilot.vision.seg_losses import LineSegLoss
from transformers import SegformerConfig, SegformerForSemanticSegmentation
import transformers
SEEDS = (42, 1337, 2026)
ARMS = ("strip","b0")
BATCH, EPOCHS, N, LR = 8, 40, 2397, 0.0005
STEPS = math.ceil(N / BATCH)
SIZE = (403,536)
clock = time.perf_counter
sha = old.sha256_file
def now(): return datetime.now(timezone.utc).isoformat(timespec="seconds")
def log(*a): print(now(), *a, flush=True)
def write(p, obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,p)
def read(p): return json.loads(p.read_text(encoding="utf-8"))
def save(p,obj):
    tmp=p.with_suffix(".tmp")
    torch.save(obj,tmp)
    os.replace(tmp,p)
def configure():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires BF16 GPU")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
def environment():
    return dict(torch=str(torch.__version__),cuda=str(torch.version.cuda),
                cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(),
                transformers=transformers.__version__,python=sys.version,numpy=np.__version__,
                cv2=cv2.__version__)
def make_network(arm,seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if arm=="strip":
        return SegUNet(arch="strip",width=1.0)
    if arm!="b0": raise ValueError(arm)
    config=SegformerConfig(num_labels=3,hidden_sizes=[32,64,160,256],depths=[2]*4,
        num_attention_heads=[1,2,5,8],sr_ratios=[8,4,2,1],decoder_hidden_size=256,
        patch_sizes=[7,3,3,3],strides=[4,2,2,2],mlp_ratios=[4]*4,
        classifier_dropout_prob=0.1,drop_path_rate=0.1)
    return SegformerForSemanticSegmentation(config)
def logits(model,x):
    if isinstance(model,SegUNet): return model(x).float()
    z=model(pixel_values=x).logits.float()
    return F.interpolate(z,size=x.shape[-2:],mode="bilinear",align_corners=False)
def order(seed,epoch):
    idx=np.random.default_rng([seed,0xabc,epoch]).permutation(N)
    return np.resize(idx,STEPS*BATCH).reshape(STEPS,BATCH)
def batch(frames,seed,step,ids):
    rng=np.random.default_rng([int(seed),0x5eed,int(step)])
    pairs=[_augment(frames[int(i)],rng,scale_jitter=.15,dappled_shadow=True) for i in ids]
    xs,ys=(np.stack(a) for a in zip(*pairs))
    digest=hashlib.sha256(xs).digest()+hashlib.sha256(ys).digest()
    return xs,ys,digest
def stream(frames,seed,epoch,steps,pool):
    ids=order(seed,epoch)[:steps]
    jobs=deque()
    for i,idx in enumerate(ids):
        jobs.append(pool.submit(batch,frames,seed,epoch*STEPS+i,idx))
        if len(jobs)>=8: yield jobs.popleft().result()
    while jobs: yield jobs.popleft().result()
def rate(t):
    if t<600: return LR*(t+1)/600
    return LR*(.01+.99*.5*(1+math.cos(math.pi*(t-600)/(EPOCHS*STEPS-601))))
def pass_epoch(arm,model,opt,crit,frames,seed,epoch,steps,pool):
    model.train()
    h=hashlib.sha256()
    started=clock()
    records=[]
    for i,(xs,ys,digest) in enumerate(stream(frames,seed,epoch,steps,pool)):
        h.update(digest)
        lr=rate(epoch*STEPS+i)
        for g in opt.param_groups: g["lr"]=lr
        x=torch.from_numpy(xs).to("cuda").permute(0,3,1,2).float().div_(255)
        y=torch.from_numpy(ys).to("cuda").long()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            z=logits(model,x)
        if z.shape!=(BATCH,3,*SIZE): raise ValueError(tuple(z.shape))
        loss=crit(z.contiguous(),y)
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        stats=[loss.item(),gn.item()]
        if not all(map(math.isfinite,stats)): raise ArithmeticError("non-finite")
        opt.step()
        records.append(stats)
        if (epoch==0 and i in (0,49,149)) or (epoch==1 and i==199):
            log(arm,seed,"update",epoch*STEPS+i+1,"loss/norm",np.mean(records,axis=0),
                "seconds in epoch",round(clock()-started,2))
    torch.cuda.synchronize()
    loss,norm=np.array(records).T
    return dict(epoch=epoch+1,updates=steps,examples=steps*BATCH,
                stream_sha=h.hexdigest(),order_sha=hashlib.sha256(order(seed,epoch)[:steps].astype("<i4")).hexdigest(),
                seconds=clock()-started,loss=loss.mean(),grad=norm.mean(),max_grad=norm.max(),
                clipped=int(np.count_nonzero(norm>1)),lr=lr,peak_mib=torch.cuda.max_memory_allocated()/1048576)
def cache(files):
    def one(f):
        p=ROOT/f["path"]
        with np.load(p,allow_pickle=False) as a:
            x,y=a["colour"],a["label"]
        if x.shape!=(*SIZE,3) or y.shape!=SIZE or x.dtype!=np.uint8 or y.dtype!=np.uint8: raise ValueError(p)
        if np.any((y>2)&(y!=255)): raise ValueError(p)
        x.flags.writeable=False
        y.flags.writeable=False
        return x,y
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(one,files))
def preflight():
    train,val=old.curate_dirs()
    manifest=old.build_input_manifest(train,val)
    identity=old.verify_dataset_identity(train,val)
    errors=old.verify_input_manifest(manifest)+identity["errors"]
    if errors: raise RuntimeError(errors)
    if old.running_game_processes(): raise RuntimeError("simulator active")
    if sha(old.DEPLOYED)!=old.DEPLOYED_SHA: raise RuntimeError("deployed SHA mismatch")
    manifest.update(dataset_id=identity["dataset_id"],deployed_sha=old.DEPLOYED_SHA)
    return manifest
def launch(arm,seed,frames,weights,meta,pool,smoke):
    tag=f"{arm}_{seed}"
    path=D/"training"/tag
    model=make_network(arm,seed)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(tag,params,"parameters")
    if not smoke:
        path.mkdir(exist_ok=True,parents=True)
        if (path/"done.json").exists():
            done=read(path/"done.json")
            if done["meta"]!=meta or done["sha"]!=sha(path/"last.pt"):
                raise RuntimeError("stale run")
            log("verified",tag)
            return
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model=model.to("cuda",memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01,fused=True)
    crit=LineSegLoss(weight=weights.to("cuda"),ignore_index=255)
    report=[]
    tmp=path/"resume.pt"
    born=now()
    if not smoke and tmp.exists():
        ck=torch.load(tmp,map_location="cpu",weights_only=True)
        if ck["meta"]!=meta or ck["arm"]!=arm or ck["seed"]!=seed: raise RuntimeError("stale resume")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state(ck["cuda"])
        report=ck["epochs"]
        born=ck["start"]
        del ck
        log("resumed at epoch",len(report))
    for epoch in range(len(report),1 if smoke else EPOCHS):
        rec=pass_epoch(arm,model,opt,crit,frames,seed,epoch,smoke or STEPS,pool)
        rec=json.loads(json.dumps(rec,allow_nan=False))
        report.append(rec)
        log(tag,"epoch",epoch+1,{k:round(rec[k],4) for k in ("seconds","loss","grad","peak_mib")},rec["stream_sha"][:10])
        if smoke: return rec
        peer=D/"training"/f"{'strip' if arm=='b0' else 'b0'}_{seed}"/"epochs.json"
        if peer.exists() and len(other:=read(peer))>epoch:
            for k in ("stream_sha","order_sha","updates","examples"):
                if rec[k]!=other[epoch][k]: raise RuntimeError(f"{tag} input mismatch {k}")
        save(tmp,dict(meta=meta,arm=arm,seed=seed,model=model.state_dict(),optimizer=opt.state_dict(),
                      epochs=report,cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),start=born))
        write(path/"epochs.json",report)
    if len(report)!=40 or sum(r["updates"] for r in report)!=12000: raise RuntimeError("budget")
    save(path/"last.pt",dict(state_dict=model.state_dict(),arm=arm,seed=seed))
    write(path/"done.json",dict(arm=arm,seed=seed,params=params,meta=meta,sha=sha(path/"last.pt"),
         start=born,end=now(),train_s=sum(r["seconds"] for r in report),
         epochs=EPOCHS,updates=12000,examples=96000,epoch_sha=sha(path/"epochs.json")))
    log("completed",tag)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",type=int,default=0)
    a=parser.parse_args()
    if not 0<=a.smoke<=100: raise ValueError(a.smoke)
    configure()
    log(environment())
    if a.smoke:
        files=[{"path":str(p)} for d in old.curate_dirs()[0] for p in sorted(d.glob("frame_*.npz"))][:64]
        frames=cache(files)
        weights=median_freq_weights(frames)
        frames=[frames[i%len(frames)] for i in range(N)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            recs=[launch(arm,42,frames,weights,None,pool,a.smoke) for arm in ("b0","strip")]
        if recs[0]["stream_sha"]!=recs[1]["stream_sha"]: raise RuntimeError("mismatch")
        write(D/"smoke.json",recs)
        log("short-run inputs match")
        return
    manifest=preflight()
    lock=read(D/"train_lock.json")
    for k,h in lock["sha"].items():
        if sha(D/k)!=h: raise RuntimeError(k)
    write(D/"sim_manifest.json",manifest)
    log("identity OK",manifest["combined_sha256"])
    frames=cache([f for f in manifest["files"] if f["split"]=="train"])
    if len(frames)!=N: raise RuntimeError(len(frames))
    weights=median_freq_weights(frames)
    log("cache ready",weights)
    meta=dict(lock=sha(D/"train_lock.json"),manifest=sha(D/"sim_manifest.json"),
              weights=weights.tolist(),env=environment())
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j,seed in enumerate(SEEDS):
            for arm in (("b0","strip") if j%2==0 else ("strip","b0")):
                launch(arm,seed,frames,weights,meta,pool,0)
    log("all six finished")
if __name__=="__main__":
    main()
