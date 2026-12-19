"""Selection coverage, sharp range bounds and paired directional sensitivity."""
from __future__ import annotations
from analysis_core import *

AXES=['H','V','U','H4','V4','Honly','Vonly','BothH','BothV']
DIFFS=[('V','H'),('U','H'),('H4','H'),('V4','V'),('Vonly','Honly'),('BothV','BothH')]

def bounds(old,new):
    """Sharp worst case for the [-1,1] near-minus-interior score. Rates use half."""
    a,b=np.broadcast_arrays(np.asarray(old,np.int64),np.asarray(new,np.int64))
    if not ((b>=a)&(a>=0)).all():raise ValueError('not an expansion')
    out=dict(old=a.sum(),added=(b-a).sum(),new=b.sum(),new_scenes=((b>0)&(a==0)).sum(),
             eligible=(a>0).sum(),now=(b>0).sum())
    if not a.sum():return dict(**out,pixels=np.nan,common=np.nan,scene=np.nan)
    change=2*(b-a)[a>0]/b[a>0]
    return dict(**out,pixels=2*(b-a).sum()/b.sum(),common=change.mean(),
                scene=(change.sum()+2*out['new_scenes'])/out['now'])

def cover():
    geo=read(A/'axes.csv')
    assert len(geo)==1056 and not geo.duplicated(['uid','width']).any()
    assert (geo.H==geo.Honly+geo.BothH).all() and (geo.V==geo.Vonly+geo.BothV).all()
    assert (geo.BothV==geo.BothH).all() and (geo.U==geo.Vonly+geo.H).all()
    assert (geo.H4>=geo.H).all() and (geo.V4>=geo.V).all()
    numbers=[];limits=[];summary=[]
    for w,x in geo.groupby('width'):
        assert len(x)==528 and x.scene.nunique()==22
        for name,t in [*x.groupby('scene'),('pooled',x)]:
            n=t[AXES].sum()
            numbers.append(dict(width=w,scene=name,frames=len(t),
                **n.to_dict(),**{a+'_frames':(t[a]>0).sum()for a in AXES},
                **{a+'_share':float(safe(n[a],n.U))for a in ('Honly','Vonly','BothH')}))
        s=x.groupby('scene')[AXES].sum()
        for axis in ('V','H'):
            limits.append(dict(width=w,axis=axis,
                    affected_frames=int((x[axis+'4']>x[axis]).sum()),
                    affected_scenes=int((s[axis+'4']>s[axis]).sum()),
                    **bounds(s[axis],s[axis+'4'])))
        for axis in AXES:
            rate=(s[axis]/s.U.replace(0,np.nan)).dropna().to_numpy()
            k=len(rate)
            z=safe(draws(rate),draws(np.ones(k)))
            summary.append(dict(width=w,axis=axis,eligible=int((s[axis]>0).sum()),
                  frames=int((x[axis]>0).sum()),support=s[axis].sum(),
                  share=s[axis].sum()/s.U.sum(),**intervals(z,k)))
    table('axis_coverage',numbers);table('axis_bounds',limits);table('axis_support',summary)
    return geo

def measure(prefix=''):
    geo=read(A/'fixed_axes.csv') if prefix else cover()
    receipt=js(A/(prefix+'axis_check.json'))
    assert receipt['geometry']==sha(A/(prefix+'axes.csv')) and receipt['sha']==sha(A/(prefix+'axis_scores.csv.gz'))
    df=read(A/(prefix+'axis_scores.csv.gz'))
    assert len(df)==receipt['rows']==len(geo)*len(TAGS)*len(AXES)
    assert not df.duplicated(['uid','tag','axis','width']).any() and set(df.tag)==set(TAGS)
    assert ((df.near2>=0)&(df.inner2>=0)&(df.near2<=2*df.n)&(df.inner2<=2*df.n)).all()
    expected=geo.melt(id_vars=['uid','width','r','scene'],value_vars=AXES,var_name='axis',value_name='pairs')
    x=df.merge(expected,on=['uid','width','r','scene','axis'],validate='many_to_one')
    assert len(x)==len(df) and x.n.eq(x.pairs).all()
    p=df.pivot(index=['uid','width','tag'],columns='axis',values='near2')
    assert p.BothH.eq(p.BothV).all() and p.U.eq(p.H+p.Vonly).all()
    assert p.U.eq(p.V+p.Honly).all()
    z=[]
    if not prefix:
        reference=read(S/'curb_by_scene.csv')
        ref=reference[reference.stage=='native'].copy()
        ref['tag']=ref.arm+'_'+ref.seed.astype(str)
        keys=['width','scene','tag']
        h=df[df.axis=='H'].groupby(keys)[['n','near2','inner2']].sum().reset_index()
        z=h.merge(ref,on=keys,validate='one_to_one')
        assert len(z)==len(h)==len(ref)
        assert (z.n==z.pairs).all() and (z.near2==z.near*2).all() and (z.inner2==z.inside*2).all()
    else:
        assert len(geo)==528 and geo.r.eq(10).all()
    intervals_out=[];scene_out=[];diffs=[]
    for w,v in df.groupby('width'):
        grids={}
        for key in AXES:
            labels,t=cube(v[v.axis==key],'scene',['n','near2','inner2'])
            assert len(labels)==22
            assert np.all(t[...,0]==t[:,0:1,0:1,0])
            t=t.astype(float)
            t[...,1:]/=2
            grids[key]=t
            valid=t[:,0,0,0]>0
            if not valid.any():continue
            subset=t[valid]
            num=len(subset)
            for site,o in zip(np.array(labels)[valid],subset):
                for i,arm in enumerate(ARMS):
                    n=int(o[0,0,0])
                    near=o[i,:,1].mean()/n
                    far=o[i,:,2].mean()/n
                    scene_out.append(dict(width=w,axis=key,scene=site,arm=arm,n=n,near=near,inner=far,delta=near-far))
            for scheme in ('scene','pixels'):
                vals=subset if scheme=='pixels' else subset/subset[...,0:1]
                b=draws(vals)
                near=safe(b[...,1],b[...,0]);far=safe(b[...,2],b[...,0])
                for metric,q in [('near',near),('inner',far),('delta',near-far)]:
                    for row in results(q,num,include_diffs=metric=='delta'):
                        intervals_out.append(dict(width=w,axis=key,scheme=scheme,metric=metric,
                                           pairs=int(subset[:,0,0,0].sum()),**row))
        for a,b in DIFFS:
            valid=(grids[a][:,0,0,0]>0)&(grids[b][:,0,0,0]>0)
            if not valid.any():continue
            for scheme in ('scene','pixels'):
                def statistic(key):
                    t=grids[key][valid]
                    f=draws(t if scheme=='pixels' else t/t[...,0:1])
                    return safe(f[...,1]-f[...,2],f[...,0])
                change=statistic(a)-statistic(b)
                for row in results(change,int(valid.sum())):
                    diffs.append(dict(width=w,contrast=a+'-'+b,scheme=scheme,**row))
    table(prefix+'axis_by_scene',scene_out);table(prefix+'axis_rates',intervals_out);table(prefix+'axis_differences',diffs)
    print('axes',len(geo),'case counts',len(df),'scene matches',len(z))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['coverage','scores'])
    if p.parse_args().mode=='coverage':cover()
    else:
        measure()
        measure('fixed_')
