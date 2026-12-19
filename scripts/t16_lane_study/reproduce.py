"""Validate the numeric replay package and compare a new, isolated set of tables.

The default run is entirely offline. No simulator, GPU, Git checkout or pictures needed.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import itertools
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
PROGRAMS=['analysis_core.py','analyse_sim.py','analyse_real.py','analyse_axes.py','verify_tables.py']

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_files(directory):
    files=set()
    for line in (directory/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        expected,rel=line.split('  ',1)
        target=(directory/rel).resolve()
        if target in files or directory not in target.parents or digest(target)!=expected:
            raise ValueError('wrong or duplicate file: '+rel)
        files.add(target)
    for p in directory.rglob('*'):
        if not p.is_file() or p.name=='SHA256SUMS' or '__pycache__' in p.parts:
            continue
        if p.resolve() not in files:
            raise ValueError('unlisted file: '+str(p.relative_to(directory)))
    print('verified files',len(files),flush=True)

def same_value(u,v):
    if u==v:
        return True
    if not u or not v:
        return False
    def floating(s):
        return any(t in s.lower() for t in ('.','e'))
    if not floating(u) and not floating(v):
        return False
    try:
        return math.isclose(float(u),float(v),rel_tol=1e-12,abs_tol=1e-12)
    except ValueError:
        return False

def compare_file(expected,actual):
    if digest(expected)==digest(actual):
        return True
    with expected.open(encoding='utf-8-sig',newline='')as f,actual.open(encoding='utf-8-sig',newline='')as g:
        for i,(x,y) in enumerate(itertools.zip_longest(csv.reader(f),csv.reader(g)),1):
            if x is None or y is None or len(x)!=len(y):
                raise ValueError((expected.name,i,'shape'))
            for j,(u,v) in enumerate(zip(x,y),1):
                if not same_value(u,v):
                    raise ValueError((expected.name,i,j,u,v))
    return False

def replay(target,exact):
    for group in ('audit','counts'):
        shutil.copytree(HERE/group,target/group)
    for py in PROGRAMS:
        shutil.copyfile(HERE/py,target/py)
    for args in (['analyse_sim.py'],['analyse_real.py'],['analyse_axes.py','scores'],['verify_tables.py']):
        subprocess.run([sys.executable,'-B',*args],cwd=target,check=True)
    produced=sorted(f.name for f in (target/'tables').glob('*.csv'))
    expected=sorted(f.name for f in (HERE/'tables').glob('*.csv'))
    if not expected or produced!=expected:
        raise ValueError((produced,expected))
    same=sum(compare_file(HERE/'tables'/s,target/'tables'/s)for s in expected)
    if digest(target/'audit/verified_tables.json')!=digest(HERE/'audit/verified_tables.json'):
        raise ValueError('independent validation totals changed')
    print('reproduced',len(expected),'tables, byte identical',same,flush=True)
    if exact and same!=len(expected):
        raise ValueError('exact CSV identity required')

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions are required, omit -O')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exact',action='store_true',help='also require byte-for-byte equality')
    parser.add_argument('--check-only',action='store_true',help='validate checksums only')
    args=parser.parse_args()
    verify_files(HERE)
    if not args.check_only:
        with tempfile.TemporaryDirectory(prefix='lane-study-')as temp:
            replay(Path(temp),args.exact)
