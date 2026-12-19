"""Isolated, batch-one timing. The repeats interleave hardware order across architectures."""
from __future__ import annotations
from study_models import *
from study_data import digest
import gc,time,subprocess,datetime

def gpu():
    args=['nvidia-smi','--query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used,clocks.sm,clocks.mem',
          '--format=csv,noheader,nounits']
    try:return subprocess.check_output(args,text=True,timeout=8).strip()
    except (FileNotFoundError,subprocess.SubprocessError):return None

@torch.inference_mode()
def run(tag,repeat,frames):
    gc.collect();torch.cuda.empty_cache()
    base=torch.cuda.memory_allocated()
    net=load_network(tag)
    params=sum(q.numel() for q in net.parameters())
    def one(src):
        x=torch.from_numpy(src).unsqueeze(0).to('cuda').permute(0,3,1,2).float().div_(255.)
        return t.logits(net,x).argmax(1)[0].byte().cpu().numpy()
    for row,x in frames[:20]:one(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    meta=dict(before=gpu(),start=t.now(),tag=tag,repeat=repeat,params=params)
    rec=[]
    for i,(path,x) in enumerate(frames):
        torch.cuda.synchronize()
        begin=time.perf_counter_ns()
        pred=one(x)
        torch.cuda.synchronize()
        elapsed=(time.perf_counter_ns()-begin)*1.e-6
        assert pred.shape==(403,536)
        rec.append(dict(tag=tag,repeat=repeat,id=i,ms=elapsed,sha=digest(pred)))
    ms=[r['ms'] for r in rec]
    data=dict(**meta,n=len(rec),p50_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),
              mean_ms=float(np.mean(ms)),peak_mib=(torch.cuda.max_memory_allocated()-base)/2**20,
              end=t.now(),after=gpu())
    print(tag,repeat,data['p50_ms'],data['p95_ms'],data['peak_mib'],flush=True)
    return rec,data

def main():
    t.configure()
    if t.old.running_game_processes():raise RuntimeError('simulator active')
    frames=[]
    for row in js(D/'sim_manifest.json')['files']:
        if row['split']!='val':continue
        p=R/row['path']
        if sha(p)!=row['sha256']:raise ValueError(p)
        with np.load(p,allow_pickle=False)as a:frames.append((p,np.ascontiguousarray(a['colour'])))
    assert len(frames)==161
    tags=[f'{a}_{s}'for i,s in enumerate(SEEDS) for a in (('strip','b0') if i%2==0 else ('b0','strip'))]
    all_rows=[];meta=[];seen={}
    for rep,order in enumerate([tags,tags[::-1]],start=1):
        for tag in order:
            rows,r=run(tag,rep,frames)
            sig=[v['sha']for v in rows]
            r['changed_between_repeats']=sum(a!=b for a,b in zip(sig,seen.get(tag,sig)))
            seen[tag]=sig
            all_rows.extend(rows);meta.append(r)
    assert len(all_rows)==1932
    table(D/'audit'/'timing.csv',all_rows)
    table(D/'audit'/'timing_summary.csv',meta)
    print('resource sample complete',len(all_rows))
if __name__=='__main__':main()
