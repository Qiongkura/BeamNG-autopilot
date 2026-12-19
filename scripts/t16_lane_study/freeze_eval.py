"""Bind the source, samples and checkpoints before generating any nonpilot inference."""
from __future__ import annotations
from study_data import *
from datetime import datetime,timezone
def run():
    source=['TRAIN.md','SAMPLE.md','DIRECTION.md','curb_audit.py','audit/axes.csv','SENSITIVITY.md','SCORING.md','train_lock.json',
            'extra_lock.json','audit_inputs.py','study_models.py','study_data.py','sim_archive.py',
            'cross_train.py','extra_train.py','predict_transfer.py','score_transfer.py','freeze_eval.py',
            'check_stages.py','standalone/axes10px.csv','public_sample.py','audi_sample.json','rlmd_remote.json','sim_manifest.json']
    inputs=['audit/'+s for s in ('real.csv','truth.csv','simulation.csv','vocab.json','near.csv',
                  'report.json','runs.csv','epochs.csv','stage_pilot.json','pilot.json')]
    src=[D/s for s in source+inputs]
    src+=[R/s for s in ['beamng_autopilot/experiments/labels.py','beamng_autopilot/vision/segmentation.py',
         'beamng_autopilot/vision/line_scope.py','beamng_autopilot/vision/yellow_line_mask.py',
         'beamng_autopilot/vision/paint_appearance.py']]
    src+=[P/f for f in ['inputs/manifest.csv','main2/groups.csv','tiles/groups.csv','lineage.json',
         'main2/events.jsonl','tiles/events.jsonl','ordinary/paths.json']]
    assert js(D/'audit/stage_pilot.json')['source']==sha(D/'score_transfer.py')
    assert js(D/'audit/pilot.json')['script']==sha(D/'predict_transfer.py')
    assert js(D/'audit/pilot.json')['checked']==540
    for name,h in js(D/'audit/report.json')['sha'].items():assert h==sha(D/'audit'/name)
    raw={Path(os.path.relpath(p,D)).as_posix():sha(p)for p in src}
    f=D/'scoring_lock.json'
    if f.exists():
        assert js(f)['sha']==raw
    else:
        if (D/'planes').exists():raise RuntimeError('prediction files already exist')
        with f.open('x',encoding='utf8')as fp:
            json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),sha=raw),fp,indent=2)
    print('scoring content lock',sha(f),len(raw))
if __name__=='__main__':run()
