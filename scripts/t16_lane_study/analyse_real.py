"""Real-road primary and prespecified sensitivity tables."""
from analysis_core import *
PARTS=['rlmd_main','rlmd_more','rlmd_day','audi_check']
STAGES=['native','stretch','grid','shape','appearance','yellow']
PIX=['tp','fp','fn','tn']

def source_panels(data):
    for name in PARTS:yield name,data[data.part==name]
    rl=data[data.source=='RLMD']
    yield 'rlmd_combined',rl
    yield 'rlmd_val_folder',rl[rl.split=='val']

def boot(panel,part,stage,scheme,out,*,save_pooled=False):
    fields=PIX
    keys,pooled=cube(panel,'cluster',fields)
    z=draws(pooled);k=len(keys)
    metric=metrics(z)
    keep_keys=['iou','precision','recall','f1','fp_neg'] if save_pooled else ['iou']
    for name in keep_keys:
        for r in results(metric[name],k):
            out.append(dict(part=part,stage=stage,scheme=scheme,metric=name,frames=panel.uid.nunique(),**r))
    return metric['iou'],k

def macro_scene(panel,part,out):
    keys,z=cube(panel,'cluster',PIX)
    valid=(z[...,0]+z[...,2])>0
    assert np.all(valid==valid[:,0:1,0:1])
    chosen=z[valid[:,0,0]]
    if not len(chosen):return
    iou=metrics(chosen)['iou']
    v=draws(np.stack([iou,np.ones_like(iou)],axis=-1))
    for r in results(safe(v[...,0],v[...,1]),len(chosen)):
        out.append(dict(part=part,stage='native',scheme='positive_clusters_equal',metric='iou',
                    frames=panel[panel.cluster.isin(np.array(keys)[valid[:,0,0]])].uid.nunique(),**r))

def pixel_summary(data):
    estimates=[];units=[];cluster=[];empty=[];effects=[];frame_macros=[];frame_values=[]
    cols=['iou','precision','recall','f1','fp_neg']
    for part,a in source_panels(data):
        seed=pooled_rows(a,['stage'])
        assert len(seed)==90
        units.append(seed.assign(part=part))
        raw=a[a.stage=='native'].copy()
        raw['union']=raw.tp+raw.fp+raw.fn
        raw['iou']=raw.tp/raw.union.replace(0,np.nan)
        raw['target']=raw.tp+raw.fn
        pos=raw[raw.target>0]
        for (arm,s),x in pos.groupby(['arm','seed']):
            frame_macros.append(dict(part=part,arm=arm,seed=s,positive_frames=len(x),
                mean_iou=x.iou.mean(),median_iou=x.iou.median(),zero_iou=int((x.tp==0).sum())))
        base=raw[(raw.target==0)&(raw.valid>0)]
        for tag in TAGS:
            r=base[base.tag==tag]
            empty.append(dict(part=part,tag=tag,n=len(r),had_fp=int((r.fp>0).sum()),fp=r.fp.sum(),
                         negative=r.valid.sum(),fp_density=float(safe(r.fp.sum(),r.valid.sum()))))
        cluster.append(pooled_rows(raw,['cluster']).assign(part=part))
        if part in PARTS:
            frame_values.append(raw[['uid','part','tag','tp','fp','fn','tn','ignored','iou','cluster']])
        bystage={}
        for stage in STAGES:
            coll=a[a.stage==stage]
            bystage[stage],k=boot(coll,part,stage,'primary_groups',estimates,save_pooled=True)
        for s,b in [('stretch','native'),('grid','native'),('shape','grid'),('appearance','shape'),
                    ('appearance','grid'),('yellow','appearance'),('yellow','grid')]:
            for r in results(bystage[s]-bystage[b],k):
                effects.append(dict(part=part,contrast=s+'-'+b,**r))
        macro_scene(raw,part,estimates)
        near=raw[raw.near_keep==1]
        if len(near):boot(near,part,'native','near_unique',estimates)
        if part in ('rlmd_main','rlmd_more'):
            for block in [2500,5000]:
                part_d=raw.assign(cluster=raw.uid.str[2:].astype(int)//block)
                boot(part_d,part,'native','block_'+str(block),estimates)
        if part=='audi_check':
            boot(raw.assign(cluster=raw.cluster.str[:8]),part,'native','date',estimates)
        if part.startswith('rlmd'):
            # Restrict known negatives to original background, preserving all six target classes.
            bg=read(A/'truth.csv')[['uid','n0']]
            b=raw.merge(bg,on='uid',validate='many_to_one')
            b['fp']=b['p0'];b['tn']=b['n0']-b['p0']
            boot(b,part,'native','background_only',estimates)
    summary=pd.concat(units,ignore_index=True)
    table('real_per_seed',summary)
    table('real_means',average(summary,['part','stage','arm'],cols+['frames']))
    table('real_intervals',estimates);table('real_stage_changes',effects)
    table('real_per_cluster',pd.concat(cluster));table('real_empty',empty)
    table('real_images',pd.concat(frame_values));table('real_image_macro',frame_macros)

def per_class(data):
    vocab=js(A/'vocab.json')
    truth=read(A/'truth.csv').set_index('uid')
    labels=[];bytype=[];means=[]
    for part,a in source_panels(data):
        system=a.source.iloc[0]
        palette=vocab[system]
        include=a.uid.unique();totals=truth.loc[include]
        groups=dict(white=[4,7,9],yellow=[5,8,10],single=[4,5],double=[7,8],solid=[4,5,7,8],
                  dashed=[9,10],crosswalk=[2],arrows=[11,12,13,14,15],
                  transverse=[2,3],other_markings=[i for i in range(1,25)if i not in palette['paint']])
        if system=='A2D2':
            choices=palette['names']
            groups={k:[choices.index(k)]for k in ['Solid line','Dashed line','Curbstone',
                    'RD normal street','Painted driv. instr.','Zebra crossing','Sidewalk']}
        cols=list(range(len(palette['names'])))+[255]
        pooled=a.groupby(['tag','stage'])[['p'+str(i)for i in cols]+PIX].sum()
        n={i:int(totals['n'+str(i)].sum())for i in cols}
        types={k:(sum(n[j]for j in ids),int((totals[['n'+str(j)for j in ids]].sum(axis=1)>0).sum()))
               for k,ids in groups.items()}
        for (tag,stage),r in pooled.iterrows():
            hits={i:int(r['p'+str(i)])for i in cols}
            skip=[*palette['ignore'],255]
            assert sum(hits[i]for i in palette['paint'])==r.tp
            assert sum(hits[j]for j in cols if j not in skip+palette['paint'])==r.fp
            if stage=='native':
                for i in cols:
                    category='paint' if i in palette['paint'] else 'ignore' if i in skip else 'negative'
                    labels.append(dict(part=part,tag=tag,cls=i,name=palette['names'][i] if i!=255 else 'unknown',
                        role=category,support=n[i],output=hits[i],rate=float(safe(hits[i],n[i])),
                        share_fp=float(safe(hits[i],r.fp)) if category=='negative' else np.nan))
            arm,seed=tag.rsplit('_',1)
            for k,ids in groups.items():
                den,nimages=types[k];v=sum(hits[i]for i in ids)
                is_pos=all(j in palette['paint']for j in ids)
                bytype.append(dict(part=part,stage=stage,arm=arm,seed=int(seed),group=k,
                    metric='recall'if is_pos else 'false_positive_rate',frames=nimages,support=den,hits=v,
                    rate=float(safe(v,den)),share_fp=float(safe(v,r.fp))if not is_pos else np.nan))
    table('class_counts',labels)
    types=pd.DataFrame(bytype)
    table('class_per_seed',types)
    table('class_means',average(types,['part','stage','arm','group','metric'],['frames','support','rate','share_fp']))

def curbs(data):
    au=data[data.part=='audi_check'].copy()
    out=[];raw=[];covered=[]
    for r in (10,5):
        col=[s+str(r)for s in ('pairs','near','inner','both')]
        n,m,f,b=col
        assert au.groupby('uid')[n].nunique().eq(1).all()
        assert ((au[b]<=au[m])&(au[b]<=au[f])&(au[m]+au[f]-au[b]<=au[n])).all()
        for stage in STAGES:
            df=au[au.stage==stage]
            cases=df[df.tag==TAGS[0]]
            if stage=='native':
                for scene,x in cases.groupby('cluster'):
                    covered.append(dict(width=r,scene=scene,n=len(x),eligible=(x[n]>0).sum(),pairs=x[n].sum()))
            keys,grid=cube(df,'cluster',col)
            for i,key in enumerate(keys):
                for a,arm in enumerate(ARMS):
                    for j,seed in enumerate(SEEDS):
                        total,near,far,both=map(int,grid[i,a,j])
                        raw.append(dict(width=r,stage=stage,scene=key,arm=arm,seed=seed,pairs=total,
                             near=near,inside=far,both=both,near_only=near-both,inside_only=far-both))
            for scheme,min_n in [('scene',1),('scene_1000',1000),('date',1),('pixels',1)]:
                ok=grid[:,0,0,0]>=min_n
                t=grid[ok]
                if not len(t):continue
                groups=np.array(keys)[ok]
                if scheme=='pixels':values=t.astype(float)
                else:values=t/t[:,:,:,0:1]
                if scheme=='date':
                    values=sums(values,np.array([s[:8]for s in groups]))
                k=len(values);boot=draws(values)
                ne=safe(boot[...,1],boot[...,0]);ins=safe(boot[...,2],boot[...,0])
                test=(t[...,1]-t[...,2])/t[...,0]
                eligible=cases[cases.cluster.isin(groups)&(cases[n]>0)]
                for what,quant in [('near',ne),('inner',ins),('delta',ne-ins)]:
                    for row in results(quant,k,include_diffs=what=='delta'):
                        key=row['arm']
                        if '-' in key:
                            z,y=key.split('-')
                            signs=(test[:,ARMS.index(z)]-test[:,ARMS.index(y)]).mean(-1)
                        else:signs=test[:,ARMS.index(key)].mean(-1)
                        out.append(dict(width=r,stage=stage,scheme=scheme,metric=what,scenes=int(ok.sum()),
                              images=len(eligible),pairs=int(eligible[n].sum()),positive=int((signs>0).sum()),
                              negative=int((signs<0).sum()),ties=int((signs==0).sum()),**row))
    table('curb_by_scene',raw);table('curb_coverage',covered)
    if out:table('curb_intervals',out)

def selection(data):
    result=[]
    for part in ('rlmd_main','audi_check'):
        m=data[(data.part==part)&(data.stage=='native')&(data.arm.isin(['strip','b0']))&(data.tp+data.fn>0)].copy()
        m['iou']=m.tp/(m.tp+m.fp+m.fn)
        p=m.pivot(index='uid',columns='tag',values='iou')
        for q in (0.1,0.5,0.9):
            rank=p.mean(axis=1);v=rank.quantile(q)
            key=(rank-v).abs().sort_values(kind='stable').index[0]
            result.append(dict(part=part,quantile=q,uid=key,target=v,overall=rank[key],**p.loc[key].to_dict()))
    table('case_selection',result)
    # Report the dominant false-positive classes on the six examples, without images.
    stats=[];vocab=js(A/'vocab.json')
    for sample in result:
        unit=data[(data.uid==sample['uid'])&(data.stage=='native')&data.arm.isin(['strip','b0'])]
        assert len(unit)==6
        palette=vocab[unit.source.iloc[0]]
        negatives=[i for i in range(len(palette['names'])) if i not in palette['paint']+palette['ignore']]
        for arm,x in unit.groupby('arm'):
            n=x[PIX].sum()
            missed={palette['names'][i]:int(x['p'+str(i)].sum()) for i in negatives}
            assert sum(missed.values())==n.fp
            ranked=sorted(missed,key=lambda k:-missed[k])
            ious=x.tp/(x.tp+x.fp+x.fn)
            stats.append(dict(part=sample['part'],uid=sample['uid'],quantile=sample['quantile'],arm=arm,
                valid=int(x.valid.iloc[0]),truth=int((x.tp+x.fn).iloc[0]),mean_iou=ious.mean(),
                min_iou=ious.min(),max_iou=ious.max(),fp_per_model=n.fp/3,fn_per_model=n.fn/3,
                dominant=ranked[0] if n.fp else '',fp_fraction=float(safe(missed[ranked[0]],n.fp))))
    table('case_descriptions',stats)

if __name__=='__main__':
    x=data('real')
    print('frames',x.uid.nunique(),'rows',len(x),flush=True)
    pixel_summary(x);print('pixel summaries OK',flush=True)
    per_class(x);print('class decomposition OK',flush=True)
    curbs(x);print('curb pair summaries OK',flush=True)
    selection(x);print('case selection OK')
