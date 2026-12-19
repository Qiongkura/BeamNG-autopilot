"""Before evaluation, cross-check offline stages against the original single-frame path."""
from __future__ import annotations
import numpy as np
from score_transfer import (pt,t,Filter,Support,stages,Segmenter,yellow_line_mask,line_scope,D,P,R,js,sha,
                            rows,digest,write_json,cv2)
from study_data import sim_item
from study_models import checkpoint,SEEDS,torch
from beamng_autopilot.experiments.labels import (lane_counts,lane_edge_counts,
       lane_instance_iou,match_lane_instances)
def direct_matrix(pred,truth,valid,left):
    n,lab,s,_=cv2.connectedComponentsWithStats((pred&valid).astype(np.uint8),connectivity=8)
    props=[lab==j for j in range(1,n) if s[j,cv2.CC_STAT_AREA]>=30 and s[j,cv2.CC_STAT_HEIGHT]>=12]
    gt=[a for a in (truth&valid&left,truth&valid&~left)if a.any()]
    return lane_instance_iou(gt,props,valid=valid)
def independent(m,pred):
    result=lane_counts(m.gt,pred,valid=m.valid)
    bands=lane_edge_counts(m.gt,pred,m.edge,valid=m.valid)['bands']
    for r,v in bands.items():result['band'+str(r)]=v['negative'];result['bad'+str(r)]=v['fp']
    if m.meta['panel'] in ('main','tiles','ordinary'):
        mat=direct_matrix(pred,m.gt,m.valid,m.left)
        for thr in [30,50,70]:
            out=match_lane_instances(mat,threshold=thr/100.)
            for k in ('tp','fp','fn'):result['i'+k+str(thr)]=out[k]
        result['objects']=mat.shape[1]
    return result

def audit():
    t.configure()
    assert line_scope.protocol()=='v8'
    images={r['uid']:r for r in rows(P/'inputs/manifest.csv')}
    keys=['s00_v0_evening_'+s+'_clean' for s in ('00','01','10','11','0w','1w','20','21')]
    keys+=['s00_v0_evening_11_'+s for s in ('faint','leaves','glare','shadow')]
    seen=0
    for seed in SEEDS:
        ck,h=checkpoint('history',seed)
        base=Segmenter(model_path=ck,device='cuda',use_half=True)
        assert base.half
        run={a['uid']:a for a in rows(P/'model'/str(seed)/'run.csv')}
        for uid in keys:
            r=images[uid]
            path=P/'inputs'/(uid+'.npz')
            assert sha(path)==r['array_sha']
            with np.load(path,allow_pickle=False)as a:
                x,gt,valid=a['rgb'],a['gt'],a['valid']
            with np.load(P/'main2/audit'/(r['group']+'.npz'),allow_pickle=False)as a:
                edge,left=a['edge'],a['left']
            z=sim_item('main',uid,x,gt,valid,site='0',edge=edge,left=left,white=1)
            source=P/'model'/str(seed)/(uid+'.npz')
            assert sha(source)==run[uid]['mask_archive']
            with torch.inference_mode():
                logits=base._infer_logits(x)
                road,bits=base._argmax_masks(logits,x)
                expected=base._postprocess(x,road.copy(),bits.copy())[1]
            pred=stages(x,[road,bits],yellow_line_mask(x).astype(bool))
            assert np.array_equal(expected,pred[2])
            with np.load(source,allow_pickle=False)as ar:
                for key,mask in zip(('network','shape','filtered','yellow'),pred):
                    old=np.unpackbits(ar[key]).reshape(bits.shape).astype(bool)
                    assert np.array_equal(old,mask),(seed,uid,key,int((old^mask).sum()))
                    fast=Support(z).count(mask)
                    for k,c in independent(z,mask).items():assert c==fast[k],(key,c,k,fast[k])
                    seen+=1
        del base
    assert seen==144
    write_json(D/'audit/stage_pilot.json',dict(seed=list(SEEDS),images=keys,
        stages=['network','shape','filtered','yellow'],checked=seen,source=sha(D/'score_transfer.py')))
    print('original half precision masks reproduced and pixel/edge/instance counts verified',seen)
if __name__=='__main__':audit()
