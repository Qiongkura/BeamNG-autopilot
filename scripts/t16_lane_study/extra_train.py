"""Prespecified sensitivity recipes. Same stream, steps, loss and optimizer as cross_train."""
import copy
from collections import Counter
from functools import lru_cache
import cross_train as t
from cross_train import (D,ROOT,sha,read,write,log,now,hashlib,torch,json,ThreadPoolExecutor,
                         SEEDS,LineSegLoss)
from fetch_encoder import F,BIN
from transformers import SegformerForImageClassification
ARMS={"b0_in":"b0","strip_ssl":"strip"}
SSL=ROOT/"logs/m5_seg/ssl_strip_W_43.pt"
SSL_SHA="cec09dacbc238edfd6a01c7a276675203231d5fb4555145e73a89a4679b88dd2"

def state_value(x):
    return (tuple(x.shape),str(x.dtype),hashlib.sha256(x.detach().cpu().contiguous().numpy()).hexdigest())
@lru_cache(maxsize=1)
def encoder():
    inventory=read(D/"encoder_source.json")
    assert inventory["sha"]["pytorch_model.bin"]==BIN
    for f,h in inventory["sha"].items(): assert sha(F/f)==h
    src=SegformerForImageClassification.from_pretrained(F,local_files_only=True,
        use_safetensors=False,weights_only=True)
    raw=torch.load(F/'pytorch_model.bin',map_location="cpu",weights_only=True)
    assert len(raw)==194
    # HF provides the version-specific key conversion. Check *every* source tensor.
    assert Counter(map(state_value,raw.values()))==Counter(map(state_value,src.state_dict().values()))
    assert len(src.segformer.state_dict())==192
    return src.segformer.state_dict()
@lru_cache(maxsize=1)
def ssl():
    if sha(SSL)!=SSL_SHA: raise RuntimeError(SSL)
    obj=torch.load(SSL,weights_only=True,map_location="cpu")
    ta=obj["train_args"];spec=ta["ssl_pretrain"]
    assert ta["init_source"]=="random" and spec["frames"]==125 and spec["epochs"]==20
    assert len(spec["runs"])==40 and all(x.replace(chr(92),'/').startswith('logs/experiments/t16_') for x in spec["runs"])
    assert set(spec["encoder_keys"])=={"e1","e2","e3","mid"}
    return {k:v for k,v in obj["state_dict"].items()if k.split('.')[0]in spec["encoder_keys"]},ta
class Standard(torch.nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
        for k,vec in (("mean",[.485,.456,.406]),("std",[.229,.224,.225])):
            self.register_buffer(k,torch.tensor(vec).reshape(1,3,1,1),persistent=False)
    def forward(self,pixel_values):return self.net(pixel_values=(pixel_values-self.mean)/self.std)

def make_extra(arm,seed,training):
    if training: weights=encoder() if arm=="b0_in" else ssl()[0]
    model=t.make_network(ARMS[arm],seed)
    if training and arm=="b0_in":
        spec=read(F/"preprocessor_config.json")
        assert spec["image_mean"]==[.485,.456,.406] and spec["image_std"]==[.229,.224,.225]
        model.segformer.load_state_dict(weights,strict=True)
        assert all(torch.equal(model.segformer.state_dict()[k],v) for k,v in weights.items())
    if training and arm=="strip_ssl":
        state=model.state_dict()
        assert set(weights)=={k for k in state if k.split(".")[0] in {"e1","e2","e3","mid"}}
        model.load_state_dict({**state,**weights},strict=True)
        assert all(torch.equal(model.state_dict()[k],v) for k,v in weights.items())
    return Standard(model) if arm=="b0_in" else model

def init_audit():
    report=dict(ssl_args=ssl()[1],ssl_sha=sha(SSL),encoder=read(D/"encoder_source.json"),initial={})
    for arm,parent in ARMS.items():
        for s in SEEDS:
            ref=t.make_network(parent,s).state_dict()
            model=make_extra(arm,s,True)
            comp=(model.net if arm=="b0_in" else model).state_dict()
            changed={k for k in ref if not torch.equal(ref[k],comp[k])}
            enc=lambda k:k.startswith("segformer.") if arm=="b0_in" else k.split(".")[0] in {"e1","e2","e3","mid"}
            assert set(ref)==set(comp) and changed and all(enc(k) for k in changed)
            assert any(not enc(k) for k in ref)
            report['initial'][f"{arm}_{s}"]=dict(tensors=len(ref),changes=len(changed),
                encoder=sum(enc(k)for k in ref),decoder_equal=True)
    write(D/"initialization.json",report)
    log(report["initial"])

def launch(arm,seed,frames,weights,pool,meta,smoke=False):
    peer=D/"training"/f"{ARMS[arm]}_{seed}"
    parent=read(peer/"done.json")
    assert parent["meta"]==meta["parent"] and sha(peer/"epochs.json")==parent["epoch_sha"]
    paired=read(peer/"epochs.json")
    tag=f"{arm}_{seed}"
    d=D/"training"/tag
    if not smoke:
        d.mkdir(parents=True,exist_ok=True)
        if (d/"done.json").exists():
            done=read(d/"done.json")
            assert done["meta"]==meta and done["sha"]==sha(d/"last.pt")
            log("verified",tag);return
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net=make_extra(arm,seed,True).to("cuda",memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=t.LR,weight_decay=.01,fused=True)
    crit=LineSegLoss(weight=weights.to("cuda"),ignore_index=255)
    params=sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert params==parent['params']
    log(tag,params,"smoke" if smoke else "formal")
    epochs=[];start=now();tmp=d/"resume.pt"
    if not smoke and tmp.exists():
        ck=torch.load(tmp,map_location="cpu",weights_only=True)
        if (ck['meta'],ck['seed'],ck['arm'])!=(meta,seed,arm):raise ValueError('wrong resume')
        net.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        epochs=ck['epochs'];start=ck['start']
        torch.set_rng_state(ck['cpu']);torch.cuda.set_rng_state(ck['cuda'])
        del ck
    for j in range(len(epochs),1 if smoke else t.EPOCHS):
        rec=t.pass_epoch(arm,net,opt,crit,frames,seed,j,12 if smoke else t.STEPS,pool)
        rec=json.loads(json.dumps(rec,allow_nan=False))
        log(tag,j+1,{k:round(rec[k],4) for k in ("loss","grad","seconds","peak_mib")})
        if smoke: return rec
        for k in ("stream_sha","order_sha","examples","updates","lr"):
            if paired[j][k]!=rec[k]: raise RuntimeError((tag,j,k))
        epochs.append(rec)
        t.save(tmp,dict(meta=meta,arm=arm,seed=seed,model=net.state_dict(),optimizer=opt.state_dict(),
                       epochs=epochs,cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),start=start))
        write(d/"epochs.json",epochs)
    assert len(epochs)==40 and sum(r["updates"]for r in epochs)==12000
    t.save(d/"last.pt",dict(state_dict=net.state_dict(),arm=arm,seed=seed))
    write(d/"done.json",dict(arm=arm,seed=seed,params=params,meta=meta,sha=sha(d/"last.pt"),
         start=start,end=now(),train_s=sum(r["seconds"] for r in epochs),
         epochs=40,updates=12000,examples=96000,epoch_sha=sha(d/"epochs.json")))
    log("completed",tag)

def run():
    t.configure()
    init_audit()
    if '--audit-only' in t.sys.argv:return
    for k,h in read(D/'train_lock.json')['sha'].items():assert sha(D/k)==h
    files=['extra_train.py','fetch_encoder.py','encoder_source.json','initialization.json',
           'SENSITIVITY.md','cross_train.py','train_lock.json','sim_manifest.json']
    lock=dict(sha={k:sha(D/k) for k in files})
    if (D/'extra_lock.json').exists():
        assert read(D/'extra_lock.json')['sha']==lock['sha']
    else:write(D/'extra_lock.json',dict(utc=now(),**lock))
    manifest=t.preflight()
    assert manifest==read(D/"sim_manifest.json")
    frames=t.cache([f for f in manifest["files"] if f["split"]=="train"])
    weights=t.median_freq_weights(frames)
    orig=dict(lock=sha(D/"train_lock.json"),manifest=sha(D/"sim_manifest.json"),
              weights=weights.tolist(),env=t.environment())
    meta=dict(lock=sha(D/'extra_lock.json'),parent=orig)
    with ThreadPoolExecutor(max_workers=4) as pool:
        if not (D/'extra_smoke.json').exists():
            checks=[launch(a,42,frames,weights,pool,meta,True) for a in ARMS]
            assert checks[0]['stream_sha']==checks[1]['stream_sha']
            write(D/'extra_smoke.json',checks)
        for i,seed in enumerate(SEEDS):
            for arm in (tuple(ARMS) if i%2==0 else tuple(ARMS)[::-1]):
                launch(arm,seed,frames,weights,pool,meta)
    log("all sensitivity runs finished")
if __name__=='__main__':run()
