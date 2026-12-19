"""Archive inputs before any formal training, preserving previous locks."""
from pathlib import Path
import json,datetime,hashlib,subprocess,os
D=Path(__file__).resolve().parent
R=Path(os.environ.get('T16_REPO',D.parent.parent/'beamng-autopilot')).resolve()
files=[D/'cross_train.py',D/'TRAIN.md',D/'smoke.json',D/'lock_train.py']
files.extend(R/f for f in ['scripts/m5_train_seg.py','scripts/m5_native536_3seed_train.py',
 'beamng_autopilot/vision/segmentation.py','beamng_autopilot/vision/seg_losses.py',
 'beamng_autopilot/experiments/manifest.py','docs/T16_NATIVE536_ROUND2_3SEED_PREREG_20261213.md'])
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
data=dict(time_utc=now,head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
          sha={Path(os.path.relpath(p,D)).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
with (D/'train_lock.json').open('x',encoding='utf-8') as f:
    json.dump(data,f,indent=2)
print(data['time_utc'],data['head'],len(data['sha']))
