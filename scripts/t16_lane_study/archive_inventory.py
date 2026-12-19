from pathlib import Path
from collections import Counter
import json,sys,hashlib,datetime,os
D=Path(__file__).resolve().parent
R=Path(os.environ.get("T16_REPO",D.parent.parent/"beamng-autopilot"))
sys.path.insert(0,str(R/"scripts"))
from fetch_real_road_bench import _parse_remote_zip_cd,RLMD_ZIP_URL
ref="a1f0fdbcb3f56c0a6cc999c7dbf860d67246bbb0"
url=RLMD_ZIP_URL.replace("/main/",f"/{ref}/")
entries=_parse_remote_zip_cd(url)
counts=Counter((str(Path(k).parent),Path(k).stem.rpartition('_')[0]) for k in entries if 'images/' in k)
print(len(entries),sum(v[1] for v in entries.values()),counts.most_common(25))
print(Counter((str(Path(k).parent))for k in entries).most_common(25))
(D/"rlmd_remote.json").write_text(json.dumps(dict(url=url,entries=entries),sort_keys=True),encoding="utf-8")
