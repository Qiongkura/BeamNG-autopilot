"""Audit public sample membership, and reproduce the orientation result from labels alone.

No simulator, trained checkpoints, local RLMD subset or PyTorch installation is needed.
Fetches A2D2 labels only if --fetch-labels is explicitly specified. Run outside Git.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import zipfile

D = Path(__file__).resolve().parent
MEMBERSHIP = 'fab288613d44a475a798739ce0a63b49b56a9ed6a50b6d4b78a02cfbfe9bff4d'
MASKS = '977cfe39a06f0159b38f6d1a3d1d2b99d8ed6bb818083ef2cda9c7c26c681cfc'
PALETTE = '985606925addb513e3d4164e1bb2c6b2b46f1bb23dc44f8fcb922d8af99ad6d1'

def checksum(lines):
    return hashlib.sha256(('\n'.join(lines)+'\n').encode('utf8')).hexdigest()

def save(path, items):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(items[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(items)
    raw = text.getvalue().encode("utf-8-sig")
    if path.exists():
        if raw != path.read_bytes():
            raise ValueError(f"existing result differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)
    print(path.name, len(items), hashlib.sha256(raw).hexdigest())

def select_rlmd(files):
    """Mirror scripts/fetch_real_road_bench.py (seed 42), independently of local filenames."""
    selected = []
    for split, seed, limit in [('train', 43, 650), ('val', 44, 100)]:
        images = {Path(k).stem for k in files if '/images/'+split+'/' in k}
        masks = {Path(k).stem for k in files if '/labels/'+split+'/' in k}
        if images != masks:
            raise ValueError("RLMD membership mismatch")
        names = sorted(k for k in images if not k.isdigit())
        numeric = sorted(images.difference(names))
        rng = random.Random(seed)
        rng.shuffle(names)
        rng.shuffle(numeric)
        n = min(len(names), limit // 4)
        selected.extend(split+'/'+k for k in sorted(names[:n]+numeric[:limit-n]))
    return selected

def rlmd():
    from fetch_full import F, H
    with F.open('rb') as file:
        h = hashlib.sha256()
        for buf in iter(lambda: file.read(1 << 20), b''):
            h.update(buf)
    if h.hexdigest() != H:
        raise ValueError("RLMD archive changed")
    with zipfile.ZipFile(F) as z:
        files = z.namelist()
    local = select_rlmd(files)
    if len(local) != 750 or checksum(local) != MEMBERSHIP:
        raise ValueError("RLMD reference names changed")
    chosen = set(local)
    records = []
    for key in sorted(files):
        if '/images/' not in key:
            continue
        name, split = Path(key).stem, Path(key).parent.name
        if split+'/'+name in chosen:
            part = 'rlmd_main' if name.isdigit() else ('rlmd_pilot' if name.startswith('day_1_') else 'rlmd_day')
        else:
            part = 'rlmd_more'
        records.append(dict(uid='r_'+name, split=split, part=part, rgb=key))
    if len(records) != 2137:
        raise ValueError("unexpected RLMD sample")
    save(D/'standalone/rlmd.csv', records)

def audi_records(root):
    scenes = json.loads((root/'scenes.json').read_text(encoding='utf8'))
    if len(scenes) != 23 or sum(scenes.values()) != 31448:
        raise ValueError("A2D2 inventory changed")
    records = []
    for s, n in sorted(scenes.items())[1:]:
        full = sorted(json.loads((root/(s+'.json')).read_text(encoding='utf8')), key=lambda x:x['key'])
        if len(full) != n:
            raise ValueError(s)
        for j in range(24):
            records.append((s, full[(2*j+1)*n//48]))
    if checksum([r['key'] for _,r in records]) != MASKS:
        raise ValueError("A2D2 sample keys changed")
    return records

def audi(fetch, fixed=False):
    import cv2
    import numpy as np
    from curb_audit import compare, sizes
    cv2.setNumThreads(1)
    meta = D/'audi_meta'
    raw = (meta/'class_list.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != PALETTE:
        raise ValueError("A2D2 label vocabulary changed")
    colors = {v:tuple(bytes.fromhex(k[1:])[::-1]) for k,v in json.loads(raw).items()}
    records = []
    for site, row in audi_records(meta):
        key = row['key']
        path = D/'private/audi'/Path(key).name
        if path.exists():
            buf = path.read_bytes()
        elif fetch:
            from inventory_audi import get
            buf = get(key)
        else:
            raise FileNotFoundError(f"{path.name}: supply local masks or pass --fetch-labels")
        if len(buf) != row['size'] or hashlib.md5(buf,usedforsecurity=False).hexdigest() != row['etag']:
            raise ValueError("unexpected label contents "+key)
        if not path.exists():
            path.parent.mkdir(exist_ok=True,parents=True)
            with path.open('xb') as f:
                f.write(buf)
        mask = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        if mask is None:
            raise ValueError(key)
        def label(name):
            return cv2.inRange(mask,colors[name],colors[name]) > 0
        road = label('RD normal street')
        curb = label('Curbstone')
        paint = label('Solid line') | label('Dashed line')
        dist = cv2.distanceTransform((~paint).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        uid = 'a_'+Path(key).stem.replace('_label_', '_camera_')
        for scale in ((10,) if fixed else (10, 5)):
            r = 10 if fixed else round(scale * road.shape[1] / 536)
            out = sizes(compare(road, curb, dist > r, r))
            records.append(dict(uid=uid,scene=site,width=scale,r=r,**out))
        if len(records)%(48 if fixed else 96) == 0:
            print('read',len(records) if fixed else len(records)//2,flush=True)
    save(D/('standalone/axes10px.csv' if fixed else 'standalone/axes.csv'), records)
    for width in ((10,) if fixed else (10, 5)):
        counts = {k:sum(row[k]for row in records if row['width']==width)
                  for k in ('H','H4','V','BothH','Honly','Vonly','U')}
        new = counts['H4']-counts['H']
        print(width, counts, 'V-only percent',100*counts['Vonly']/counts['U'],
              'extra H pairs',new,'pooled contrast bound [pp]',200*new/counts['H4'])
    if not fixed and (D/'audit/axes.csv').exists():
        if (D/'audit/axes.csv').read_bytes() != (D/'standalone/axes.csv').read_bytes():
            raise ValueError("geometry tables differ")
        print('identical to evaluation geometry')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=('rlmd','audi','both'))
    parser.add_argument('--fetch-labels',action='store_true')
    parser.add_argument('--original-10',action='store_true',help='diagnostic only: ten original pixels')
    args = parser.parse_args()
    if args.source in ('rlmd','both'):
        rlmd()
    if args.source in ('audi','both'):
        audi(args.fetch_labels, args.original_10)
