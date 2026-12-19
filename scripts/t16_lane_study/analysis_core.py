"""Offline, model-free tables from integer case records. Python, NumPy, Pandas only."""
from __future__ import annotations
import os,sys,csv,json,hashlib,math,gzip
from pathlib import Path
from functools import lru_cache
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
A=D/'audit'
S=D/'tables'
SEEDS=(42,1337,2026)
ARMS=('strip','b0','strip_ssl','b0_in','history')
TAGS=[f'{a}_{s}'for a in ARMS for s in SEEDS]
COMPS=[('b0','strip'),('b0_in','b0'),('strip_ssl','strip')]
BOOT=10000;RNG=20261219
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf8'))
def table(name,items):
    df=items if isinstance(items,pd.DataFrame)else pd.DataFrame(items)
    if not len(df):raise ValueError('empty '+name)
    S.mkdir(exist_ok=True)
    df.to_csv(S/(name+'.csv'),index=False,float_format='%.15g',encoding='utf-8-sig',lineterminator='\n')
def read(f,**kwargs):return pd.read_csv(f,encoding='utf-8-sig',keep_default_na=False,**kwargs)
def data(kind):
    assert kind in ('real','sim')
    receipts=read(A/f'counts_{kind}.csv')
    logs=[]
    for rec in receipts.to_dict('records'):
        p=D/'counts'/kind/('%04d.csv.gz'%rec['part'])
        if sha(p)!=rec['sha']:raise ValueError(f'changed file {p.name}')
        logs.append(p)
    result=pd.concat([read(p,na_values=['']) for p in logs],ignore_index=True)
    assert len(result)==receipts['rows'].sum()
    if kind=='sim':
        keys=read(A/'simulation.csv',dtype={k:str for k in ('state','site','strict','usable','gap','left_white')})
        keys['key']=keys.panel+':'+keys.uid
        cols=['key','panel','group','site','state','condition','gap','strict','usable','left_white']
        n=4;unit='key'
    else:
        keys=read(A/'real.csv')
        keys=keys[keys.include==1]
        cols=['uid','part','source','split','cluster','near_keep']
        n=6;unit='uid'
    assert set(keys[unit])==set(result[unit]) and keys[unit].is_unique
    assert len(result)==n*len(TAGS)*len(keys) and set(result.tag)==set(TAGS)
    assert not result.duplicated([unit,'stage','tag']).any()
    assert (result.tp+result.fp+result.fn+result.tn==result.valid).all()
    assert (result[['tp','fp','fn','tn']]>=0).all().all()
    assert result.groupby(unit).valid.nunique().max()==1
    assert (result.tp+result.fn).groupby(result[unit]).nunique().max()==1
    out=result.merge(keys[cols],on=unit,how='left',validate='many_to_one')
    out['arm']=out.tag.str.rsplit('_',n=1).str[0]
    out['seed']=out.tag.str.rsplit('_',n=1).str[-1].astype(int)
    return out
def safe(a,b):
    a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float))
    return np.divide(a,b,where=b>0,out=np.full(a.shape,np.nan))
def metrics(z):
    tp,fp,fn,tn=(z[...,i]for i in range(4))
    return dict(iou=safe(tp,tp+fp+fn),precision=safe(tp,tp+fp),recall=safe(tp,tp+fn),
             f1=safe(2*tp,2*tp+fp+fn),fp_neg=safe(fp,fp+tn))
def flat_rates(row):
    return {k:float(v)for k,v in metrics(np.array([row[k]for k in ('tp','fp','fn','tn')])).items()}
@lru_cache(maxsize=16)
def weights(n):
    idx=np.random.default_rng(RNG).integers(0,n,size=(BOOT,n))
    counts=np.zeros((BOOT,n),np.int32)
    np.add.at(counts,(np.arange(BOOT)[:,None],idx),1)
    return counts.astype(np.float64)
def sums(counts,groups=None):
    if groups is None:return counts
    cats=sorted(set(groups))
    return np.stack([counts[np.asarray(groups)==c].sum(axis=0)for c in cats])
def draws(counts):
    # Full estimate followed by leave-one-cluster estimates and bootstrap draws.
    k=len(counts)
    flat=counts.reshape(k,-1).astype(float)
    overall=flat.sum(0,keepdims=True)
    return np.concatenate((overall,overall-flat,weights(k)@flat)).reshape((-1,)+counts.shape[1:])
def intervals(vector,k):
    if len(vector)!=1+k+BOOT:raise ValueError('bootstrap length')
    loo=vector[1:k+1];b=vector[k+1:]
    usable=b[np.isfinite(b)]
    lo,hi=np.percentile(usable,[2.5,97.5]) if len(usable) and k>1 else (np.nan,np.nan)
    return dict(value=float(vector[0]),low=lo,high=hi,clusters=k,
                loo_min=np.nanmin(loo)if k>1 and np.isfinite(loo).any()else np.nan,
                loo_max=np.nanmax(loo)if k>1 and np.isfinite(loo).any()else np.nan,draws=len(usable))
def results(grid,k,include_diffs=True):
    # [draw, arm, seed]. A seed without a denominator cannot silently disappear.
    assert grid.shape==(1+k+BOOT,len(ARMS),len(SEEDS))
    per_arm=grid.mean(-1)
    for i,arm in enumerate(ARMS):
        yield dict(arm=arm,**intervals(per_arm[:,i],k),
             **{f'seed{s}':grid[0,i,j]for j,s in enumerate(SEEDS)})
    if include_diffs:
        for a,b in COMPS:
            i,j=ARMS.index(a),ARMS.index(b)
            yield dict(arm=a+'-'+b,**intervals(per_arm[:,i]-per_arm[:,j],k),
                  **{f'seed{s}':grid[0,i,u]-grid[0,j,u]for u,s in enumerate(SEEDS)})
def cube(df,group,fields):
    keys=sorted(df[group].unique())
    ix=pd.MultiIndex.from_product([keys,TAGS],names=[group,'tag'])
    z=df.groupby([group,'tag'],sort=False)[fields].sum().reindex(ix)
    if z.isna().any().any():raise ValueError('incomplete groups')
    return keys,z.to_numpy().reshape(len(keys),len(ARMS),len(SEEDS),len(fields))
def pooled_rows(df,by,fields=None):
    need=['tp','fp','fn','tn']+list(fields or [])
    use=by+['arm','seed']
    x=df.groupby(use,as_index=False)[need].sum()
    x['frames']=df.groupby(use,as_index=False).size()['size']
    for k,v in metrics(x[['tp','fp','fn','tn']].to_numpy()).items():x[k]=v
    return x
def average(per,keys,cols):
    assert per.groupby(keys).size().eq(len(SEEDS)).all()
    group=per.groupby(keys)
    val=group[cols].mean()
    return val.where(group[cols].count()==len(SEEDS)).reset_index()
