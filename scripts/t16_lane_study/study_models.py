"""Load exactly the registered last checkpoints and compare every input receipt."""
from __future__ import annotations
import os
os.environ.update(BEAMNG_PROTOCOL="v8",BEAMNG_LINE_DILATE_PX="0",BEAMNG_LINE_APPEARANCE_GATE="1",
                  BEAMNG_SEG_PROB_GATE="0",BEAMNG_SEG_ZONES="0",BEAMNG_YELLOW_FUSION="1")
import cross_train as t
from extra_train import make_extra
from study_data import D,P,R,sha,js,table,write_json
import numpy as np
import torch
SEEDS=t.SEEDS
ARMS=('strip','b0','strip_ssl','b0_in','history')
TAGS=[f'{a}_{s}'for a in ARMS for s in SEEDS]
def checkpoint(arm,seed):
    tag=f'{arm}_{seed}'
    if arm=='history':
        record=js(P/'lineage.json')['seeds'][str(seed)]
        p=R/f'logs/experiments/native536_round2_3seed/seed{seed}/checkpoint_last.pt'
        h=record['sha']
        assert record['steps']==12000 and h==js(P/'model'/str(seed)/'config.json')['ck_sha']
    else:
        folder=D/'training'/tag
        p=folder/'last.pt'
        record=js(folder/'done.json')
        assert record['seed']==seed and record['arm']==arm
        h=record['sha']
    if sha(p)!=h:raise ValueError(f'checkpoint has changed {tag}')
    return p,h

def load_network(tag):
    arm,seed=tag.rsplit('_',1);seed=int(seed)
    p,_=checkpoint(arm,seed)
    data=torch.load(p,map_location='cpu',weights_only=True)
    if arm=='history':
        if data['dataset_id']!=t.old.DATASET_ID:raise ValueError('wrong original data')
        net=t.make_network('strip',seed)
    else:
        assert (data['arm'],data['seed'])==(arm,seed)
        net=t.make_network(arm,seed) if arm in t.ARMS else make_extra(arm,seed,False)
    net.load_state_dict(data['state_dict'],strict=True)
    assert all(torch.isfinite(p).all().item()for p in net.state_dict().values())
    return net.to('cuda',memory_format=torch.channels_last).eval()

def certify():
    runs=[];stack=[]
    for key in ('train_lock','extra_lock'):
        for f,h in js(D/(key+'.json'))['sha'].items():
            if sha(D/f)!=h:raise ValueError(f)
    assert sha(t.old.DEPLOYED)==t.old.DEPLOYED_SHA
    assert js(D/'train_lock.json')['sha']['cross_train.py']==sha(D/'cross_train.py')
    for seed in SEEDS:
        reference=None
        for arm in ARMS:
            p,h=checkpoint(arm,seed)
            folder=p.parent
            if arm=='history':
                hist=js(P/'lineage.json')['seeds'][str(seed)]
                runs.append(dict(arm=arm,seed=seed,sha=h,updates=12000,examples=95880,params=880403,
                                 seconds=hist['time'],peak_mib='',final_loss='',clipped='',hash_epochs=''))
                continue
            done=js(folder/'done.json');ep=js(folder/'epochs.json')
            assert done['epoch_sha']==sha(folder/'epochs.json')
            assert done['epochs']==len(ep)==40
            assert [r['epoch']for r in ep]==list(range(1,41))
            assert done['updates']==sum(x['updates']for x in ep)==12000
            assert done['examples']==sum(x['examples']for x in ep)==96000
            meta=done['meta'].get('parent',done['meta'])
            if 'parent'in done['meta']:assert done['meta']['lock']==sha(D/'extra_lock.json')
            assert meta['manifest']==sha(D/'sim_manifest.json') and meta['lock']==sha(D/'train_lock.json')
            assert all(np.isfinite([e['loss'],e['max_grad'],e['grad']]).all()for e in ep)
            signature=(meta,[[r[k]for k in ('examples','updates','lr','stream_sha','order_sha')]for r in ep])
            if reference is not None:assert reference==signature
            else:reference=signature
            runs.append(dict(arm=arm,seed=seed,sha=h,updates=12000,examples=96000,params=done['params'],
                     seconds=done['train_s'],peak_mib=max(r['peak_mib']for r in ep),final_loss=ep[-1]['loss'],
                     clipped=sum(r['clipped']for r in ep),hash_epochs=done['epoch_sha']))
            stack.extend([dict(arm=arm,seed=seed,**r)for r in ep])
    assert len(stack)==480 and len(runs)==15
    table(D/'audit'/'runs.csv',runs)
    table(D/'audit'/'epochs.csv',stack)

def inputs(arrays):
    return torch.from_numpy(np.stack(arrays)).to("cuda").permute(0,3,1,2).float().div_(255.)
def scores(model,x):
    return t.logits(model,x).permute(0,2,3,1).contiguous().cpu().numpy()

if __name__=='__main__':
    t.configure()
    certify()
    print('15 final weights, 12 complete new runs, 480 epoch receipts, paired order, bytes and rates match.')
