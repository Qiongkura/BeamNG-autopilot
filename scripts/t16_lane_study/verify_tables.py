"""Second implementation of the main summaries: csv, raw integers and direct resampling.

Intentionally does not import pandas, torch, analysis_core, or the scoring code.
Run next to a result bundle to audit published values without model weights or images.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import csv,gzip,hashlib,json,math,os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
D=Path(__file__).resolve().parent
A=D/'audit'
T=D/'tables'
SEEDS=[42,1337,2026]
ARMS=['strip','b0','strip_ssl','b0_in','history']
TAGS=[a+'_'+str(s) for a in ARMS for s in SEEDS]
DIFFS=['b0-strip','strip_ssl-strip','b0_in-b0']
SCORES=Counter()
def file_rows(path):
    with (gzip.open if path.name.endswith('.gz') else open)(path,'rt',encoding='utf-8-sig',newline='')as f:
        yield from csv.DictReader(f)

def inventory(kind):
    for rec in file_rows(A/('counts_'+kind+'.csv')):
        f=D/'counts'/kind/('%04d.csv.gz'%int(rec['part']))
        if hashlib.sha256(f.read_bytes()).hexdigest()!=rec['sha']:raise ValueError(f)
        rows=list(file_rows(f))
        assert len(rows)==int(rec['rows'])
        SCORES['count_rows']+=len(rows)
        yield from rows

def indexed(name,columns):
    keys=columns.split()
    out={}
    for row in file_rows(T/(name+'.csv')):
        key=tuple(row[k] for k in keys)
        assert key not in out,(name,key)
        out[key]=row
    return out

def number(r,k,x):
    expected=float(r[k]) if r[k] else math.nan
    if not ((math.isnan(expected) and math.isnan(x)) or math.isclose(expected,x,rel_tol=3e-13,abs_tol=3e-13)):
        raise ValueError((k,x,expected,r))
    SCORES['numbers']+=1

def ratio(a,b):
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.where(b>0,a/b,np.nan)

@lru_cache(maxsize=32)
def indices(k):
    return np.random.default_rng(20261219).choice(k,(10000,k),replace=True)

def direct(x):
    """All groups, single deletions, then 10,000 explicit samples. No frequency weights."""
    n=len(x);total=x.sum(axis=0)
    out=np.empty((10001+n,)+x.shape[1:],np.float64)
    out[0]=total;out[1:1+n]=total-x
    for lo in range(0,10000,250):
        draws=indices(n)[lo:lo+250]
        out[1+n+lo:1+n+lo+len(draws)]=x[draws].sum(axis=1)
    return out

def check(rows,keys,dist,k,kind,diffs=True):
    assert dist.shape==(10001+k,15)
    all_seeds={arm:dist[:,i*3:i*3+3] for i,arm in enumerate(ARMS)}
    if diffs:
        for contrast in DIFFS:
            left,right=contrast.split('-')
            all_seeds[contrast]=all_seeds[left]-all_seeds[right]
    for arm,per_seed in all_seeds.items():
        rec=rows[keys+(arm,)]
        z=per_seed.mean(axis=1)
        samples=z[k+1:];samples=samples[np.isfinite(samples)]
        loo=z[1:k+1];loo=loo[np.isfinite(loo)]
        for j,s in enumerate(SEEDS):number(rec,'seed'+str(s),per_seed[0,j])
        number(rec,'value',z[0])
        number(rec,'clusters',k)
        number(rec,'draws',len(samples))
        number(rec,'loo_min',min(loo)if k>1 and len(loo)else math.nan)
        number(rec,'loo_max',max(loo)if k>1 and len(loo)else math.nan)
        ends=np.quantile(samples,[.025,.975])if k>1 and len(samples)else (math.nan,math.nan)
        for key,value in zip(('low','high'),ends):number(rec,key,value)
        SCORES[kind]+=1

def pixel_estimates(totals):
    tp,fp,fn,tn=np.moveaxis(totals,-1,0)
    return {'iou':ratio(tp,tp+fp+fn),'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),
            'fp_neg':ratio(fp,fp+tn),'f1':ratio(2*tp,2*tp+fp+fn)}

def pixels(r):return tuple(int(r[c])for c in ('tp','fp','fn','tn'))
def matrix(counts):
    return np.asarray([[counts[key,tag]for tag in TAGS]for key in sorted({a for a,b in counts})])
def aggregate(d,key,x):
    if key not in d:d[key]=list(x)
    else:
        for j,v in enumerate(x):d[key][j]+=v

def simulation():
    meta={r['panel']+':'+r['uid']:r for r in file_rows(A/'simulation.csv')}
    dev=defaultdict(dict);control=defaultdict(dict)
    for r in inventory('sim'):
        m=meta[r['key']];panel=m['panel']
        if panel=='dev':
            aggregate(dev[r['stage']],(m['site'],r['tag']),pixels(r))
        if panel not in ('main','tiles') or m['condition']!='clean' or m['strict']!='1':continue
        st=m['state']
        if st not in ('00','10','01','11'):continue
        if st.endswith('0'):
            x=[int(r['bad'+w])/int(r['band'+w])for w in ('10','5','2')]
        else:
            tp,_,fn,_=pixels(r);hit=int(r['itp50']);miss=int(r['ifn50'])
            x=[tp/(tp+fn),hit/(hit+miss),int(r['white_tp'])/int(r['white_gt']),
               int(r['yellow_tp'])/int(r['yellow_gt'])]
        row=control[panel,r['stage'],st[1]]
        key=(m['site'],m['group'],r['tag'],st[0])
        assert key not in row
        row[key]=x
    devref=indexed('dev_intervals','stage metric arm')
    for stage,cells in dev.items():
        counts=matrix(cells)
        for metric,draws in pixel_estimates(direct(counts)).items():
            check(devref,(stage,metric),draws,len(counts),'development')
    pairs=indexed('sim_paired','panel subset stage contrast metric arm')
    for (panel,stage,paint),q in control.items():
        fields=['edge10','edge5','edge2']if paint=='0' else ['pixel_recall','hit','white_recall','yellow_recall']
        contrast='1'+paint+'-0'+paint
        sites=defaultdict(list)
        for site,group,tag,src in q:
            if src=='1':
                a=np.array(q[site,group,tag,'1'])
                sites[site,tag].append(a-q[site,group,tag,'0'])
            else:assert (site,group,tag,'1')in q
        assert len(q)==(117 if panel=='main'else 32)*30
        change=matrix({k:np.mean(t,axis=0)for k,t in sites.items()})
        n=len(change)
        assert n==(20 if panel=='main'else 8)
        dist=direct(change)/direct(np.ones(n))[:,None,None]
        for j,metric in enumerate(fields):
            check(pairs,(panel,'strict',stage,contrast,metric),dist[:,:,j],n,'paired')
    print('dev and strict matched stations',dict(SCORES),flush=True)

def real():
    meta={r['uid']:r for r in file_rows(A/'real.csv')if r['include']=='1'}
    truth={r['uid']:r for r in file_rows(A/'truth.csv')}
    sets=defaultdict(dict);bands=defaultdict(dict)
    for r in inventory('real'):
        uid=r['uid'];tag=r['tag'];m=meta[uid];s=m['cluster']
        stage=r['stage'];parts=[m['part']]
        if m['source']=='RLMD':
            parts.append('rlmd_combined')
            if m['split']=='val':parts.append('rlmd_val_folder')
        p=pixels(r)
        assert p[0]+p[2]==int(m['truth']) and sum(p)==int(m['valid'])
        for part in parts:
            aggregate(sets[part,stage,'primary_groups'],(s,tag),p)
            if stage!='native':continue
            if m['near_keep']=='1':aggregate(sets[part,stage,'near_unique'],(s,tag),p)
            if part in ('rlmd_main','rlmd_more'):
                for k in (2500,5000):
                    aggregate(sets[part,stage,'block_'+str(k)],(int(uid[2:])//k,tag),p)
            if m['source']=='RLMD':
                fp=int(r['p0'])
                aggregate(sets[part,stage,'background_only'],(s,tag),(p[0],fp,p[2],int(truth[uid]['n0'])-fp))
            else:aggregate(sets[part,stage,'date'],(s[:8],tag),p)
        if m['part']=='audi_check':
            for width in ('10','5'):
                aggregate(bands[width,stage],(s,tag),
                         tuple(int(r[name+width])for name in ('pairs','near','inner')))
    estimates=indexed('real_intervals','part stage scheme metric arm')
    changes=indexed('real_stage_changes','part contrast arm')
    stages=defaultdict(dict)
    for (part,stage,scheme),c in sets.items():
        t=matrix(c);n=len(t)
        z=pixel_estimates(direct(t))
        for metric,q in z.items():
            if scheme!='primary_groups'and metric!='iou':continue
            check(estimates,(part,stage,scheme,metric),q,n,'real')
        if scheme!='primary_groups':continue
        stages[part][stage]=z['iou']
        if stage=='native':
            valid=t[:,0,0]+t[:,0,2]>0
            k=int(valid.sum())
            if k:
                values=direct(pixel_estimates(t[valid])['iou'])
                means=ratio(values,direct(np.ones(k))[:,None])
                check(estimates,(part,stage,'positive_clusters_equal','iou'),means,k,'real')
    for part,q in stages.items():
        for contrast in sorted({c for a,c,b in changes if a==part}):
            a,b=contrast.split('-')
            check(changes,(part,contrast),q[a]-q[b],len(q[a])-10001,'real_changes')
    assert SCORES['real']==len(estimates) and SCORES['real_changes']==len(changes)
    print('all source intervals and stage deltas',dict(SCORES),flush=True)
    curbref=indexed('curb_intervals','width stage scheme metric arm')
    for (width,stage),cells in bands.items():
        keys=sorted({s for s,t in cells})
        raw=matrix(cells)
        for scheme in ('scene','scene_1000','pixels','date'):
            ok=raw[:,0,0]>=(1000 if scheme=='scene_1000'else 1)
            if not ok.any():continue
            x=raw[ok]
            if scheme!='pixels':x=x/x[:,:,0,None]
            if scheme=='date':
                dates=[key[:8]for key,flag in zip(keys,ok)if flag]
                x=np.array([x[np.equal(dates,date)].sum(axis=0)for date in sorted(set(dates))])
            test_pair(curbref,(width,stage,scheme),x,'curb')
    assert SCORES['curb']==len(curbref)

def test_pair(ref,keys,x,kind):
    d=direct(x);n=len(x)
    for label,num in [('near',d[:,:,1]),('inner',d[:,:,2]),('delta',d[:,:,1]-d[:,:,2])]:
        check(ref,keys+(label,),ratio(num,d[:,:,0]),n,kind,diffs=label=='delta')

def axes(prefix=''):
    support=defaultdict(dict)
    for r in file_rows(A/(prefix+'axis_scores.csv.gz')):
        aggregate(support[r['width'],r['axis']],(r['scene'],r['tag']),
                  (2*int(r['n']),int(r['near2']),int(r['inner2'])))
    estimates=indexed(prefix+'axis_rates','width axis scheme metric arm')
    changes=indexed(prefix+'axis_differences','width contrast scheme arm')
    arrays={k:matrix(c)for k,c in support.items()}
    for (width,axis),t in arrays.items():
        x=t[t[:,0,0]>0]
        if not len(x):continue
        for scheme in ('scene','pixels'):
            test_pair(estimates,(width,axis,scheme),x/x[:,:,0,None] if scheme=='scene' else x,prefix+'axis')
    for width,contrast,scheme in sorted(set(key[:3]for key in changes)):
        a,b=[arrays[width,i]for i in contrast.split('-')]
        chosen=(a[:,0,0]>0)&(b[:,0,0]>0)
        def rate(z):
            z=z[chosen];h=z[:,:,1]-z[:,:,2];d=z[:,:,0]
            if scheme=='scene':h=h/d;d=np.ones_like(h)
            return ratio(direct(h),direct(d))
        check(changes,(width,contrast,scheme),rate(a)-rate(b),chosen.sum(),prefix+'axis_changes')
    assert SCORES[prefix+'axis']==len(estimates) and SCORES[prefix+'axis_changes']==len(changes)
    print('paired direction differences',dict(SCORES),flush=True)

if __name__=='__main__':
    simulation()
    real()
    axes()
    axes('fixed_')
    print(json.dumps(dict(SCORES),sort_keys=True))
    (A/'verified_tables.json').write_text(json.dumps(dict(SCORES),indent=2,sort_keys=True)+'\n',encoding='utf8')
