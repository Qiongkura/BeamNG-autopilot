"""Station-paired simulator diagnostics and model-only development pixel scores."""
from analysis_core import *
PIX=['tp','fp','fn','tn']
THR=[30,50,70]
INSTANCE=['i'+k+str(t)for t in THR for k in ('tp','fp','fn')]
COLOR=[k+'_'+q for k in ('white','yellow')for q in ('gt','tp','match')]
BAND=['band2','bad2','band5','bad5','band10','bad10']
RAW=['objects','any_object']+BAND+INSTANCE+COLOR

def columns(q):
    z=q.copy()
    for r in (2,5,10):z['edge'+str(r)]=safe(z['bad'+str(r)],z['band'+str(r)])
    z['pixel_recall']=safe(z.tp,z.tp+z.fn)
    z['hit']=safe(z.itp50,z.itp50+z.ifn50)
    for color in ('white','yellow'):
        z[color+'_recall']=safe(z[color+'_tp'],z[color+'_gt'])
    return z

def summarize(df,by):
    p=pooled_rows(df,by,RAW)
    p=columns(p)
    for c in ('white','yellow'):
        # Reference coverage is one per colour per positive frame.
        p[c+'_hit']=safe(2*p[c+'_match'],p.itp50+p.ifn50)
    for r in THR:
        a,b,c=[p['i'+k+str(r)] for k in ('tp','fp','fn')]
        p['f1_'+str(r)]=safe(2*a,2*a+b+c)
    p['fp_frames']=p.any_object/p.frames
    p['fp_objects']=p['objects']/p.frames
    keep=['frames','iou','precision','recall','f1','edge2','edge5','edge10','hit','f1_30','f1_50',
          'f1_70','white_recall','yellow_recall','white_hit','yellow_hit','fp_frames','fp_objects']
    return p,average(p,by+['arm'],keep)

def control_panels(raw):
    for panel in ('main','tiles'):
        a=raw[(raw.panel==panel)&(raw.condition=='clean')]
        z=a[a.strict=='1']
        yield panel,'strict',z
        if panel=='main':
            yield panel,'valid',a[a.usable=='1']
            yield panel,'all',a
            yield panel,'near',z[z.gap.astype(float)<.5]
            yield panel,'far',z[z.gap.astype(float)>.5]

def paired(raw):
    output=[];sites=[];stages=[]
    for panel,subset,rows in control_panels(raw):
        a=columns(rows)
        if subset in ('near','far','strict'):
            expected={'main':{'strict':117,'near':60,'far':57},'tiles':{'strict':32}}[panel][subset]
            assert a.group.nunique()==expected,(panel,subset,a.group.nunique())
        spec=[('10','00',['edge10','edge2','edge5','fp','any_object']),
              ('11','01',['pixel_recall','hit','white_recall','yellow_recall','white_match','yellow_match'])]
        if subset=='strict' and panel=='main':
            spec.extend([('20','00',['edge10','fp']),('10','20',['edge10','fp']),
              ('0s','00',['edge10','fp']),('1s','10',['edge10','fp']),
              ('21','01',['pixel_recall','hit']),('0w','01',['pixel_recall','hit']),
              ('1w','11',['pixel_recall','hit'])])
        for stage in ('grid','shape','appearance','yellow'):
            if subset in ('all','valid')and stage!='grid':continue
            part=a[a.stage==stage]
            for u,v,fields in spec:
                def select(st):
                    block=part[part.state==st].set_index(['site','group','tag']).sort_index()
                    return block[fields].astype(float)
                x,y=select(u),select(v)
                assert x.index.equals(y.index) and x.index.is_unique
                diff=(x-y).reset_index()
                if diff[fields].isna().any().any():
                    # Nothing imputed for incomplete groups. Report in the coverage file.
                    if subset=='all': continue
                    raise ValueError((panel,subset,u,v))
                m=diff.groupby(['site','tag'])[fields].mean().reset_index()
                keys,g=cube(m,'site',fields)
                n=len(keys)
                full=draws(g);den=draws(np.ones((n,1,1,1)))
                estimates=safe(full,den)
                for i,metric in enumerate(fields):
                    gmeans=g[...,i].mean(-1)
                    anchors=dict(panel=panel,subset=subset,stage=stage,contrast=u+'-'+v,
                                  metric=metric,groups=diff.group.nunique())
                    for item in results(estimates[...,i],n):
                        label=item['arm']
                        if '-'in label:
                            hi,lo=label.split('-')
                            vec=gmeans[:,ARMS.index(hi)]-gmeans[:,ARMS.index(lo)]
                        else:vec=gmeans[:,ARMS.index(label)]
                        output.append(dict(**anchors,positive=int((vec>0).sum()),negative=int((vec<0).sum()),
                                     ties=int((vec==0).sum()),**item))
                    if subset=='strict' and u in ('10','11') and v in ('00','01'):
                        for no,k in enumerate(keys):
                            for j,arm in enumerate(ARMS):
                                sites.append(dict(**anchors,site=k,arm=arm,change=gmeans[no,j],
                                           **{f'seed{seed}':g[no,j,r,i]for r,seed in enumerate(SEEDS)}))
        if subset=='strict':
            for state,metric in [('10','edge10'),('11','pixel_recall'),('11','hit')]:
                z=a[a.state==state].pivot(index=['site','group','tag'],columns='stage',values=metric).reset_index()
                for after,before in [('appearance','shape'),('appearance','grid'),('yellow','appearance'),('yellow','grid')]:
                    z['delta']=z[after]-z[before]
                    m=z.groupby(['site','tag']).delta.mean().reset_index()
                    keys,g=cube(m,'site',['delta']);n=len(keys)
                    stat=safe(draws(g[...,0]),draws(np.ones((n,1,1))))
                    for item in results(stat,n):
                        stages.append(dict(panel=panel,state=state,metric=metric,contrast=after+'-'+before,**item))
    table('sim_paired',output);table('sim_sites',sites);table('sim_stage_changes',stages)

def development(data):
    dev=data[data.panel=='dev']
    assert dev.key.nunique()==161
    details=pooled_rows(dev,['stage'])
    table('dev_seed',details)
    table('dev_means',average(details,['stage','arm'],['frames','iou','precision','recall','f1','fp_neg']))
    table('dev_by_run',pooled_rows(dev,['stage','site']))
    out=[]
    for st in sorted(dev.stage.unique()):
        keys,z=cube(dev[dev.stage==st],'site',PIX)
        for k,rate in metrics(draws(z)).items():
            for r in results(rate,len(keys)):out.append(dict(stage=st,metric=k,**r))
    table('dev_intervals',out)
    neg=data[data.panel=='ordinary']
    assert neg.key.nunique()==30 and (neg.tp+neg.fn).sum()==0
    n,m=summarize(neg,['stage'])
    table('ordinary_seed',n);table('ordinary_means',m)

def pooled(raw):
    both=raw[raw.strict=='1']
    p,q=summarize(both,['panel','state','condition','stage'])
    table('sim_state_seed',p);table('sim_state_means',q)
    clean=both[both.condition=='clean']
    tables=[];means=[]
    for panel,subset,sel in control_panels(raw):
        if subset not in ('strict','near','far'):continue
        for key,states in [('factorial',['00','10','01','11']),('normal',['01','11']),
                            ('unpainted',['00','10']),('dim',['0w','1w'])]:
            if key=='dim' and panel!='main':continue
            group=sel[sel.state.isin(states)]
            p,q=summarize(group,['stage'])
            tables.append(p.assign(panel=panel,subset=subset,scope=key))
            means.append(q.assign(panel=panel,subset=subset,scope=key))
    table('sim_panel_seed',pd.concat(tables));table('sim_panel_means',pd.concat(means))
    m=clean[clean.state.isin(['01','11'])]
    m=m.assign(gap_group=np.where(m.gap.astype(float)<.5,'near','far'))
    g,q=summarize(m,['panel','state','stage','gap_group'])
    table('sim_color_seed',g);table('sim_color_means',q)
def run():
    x=data('sim')
    print('simulation frames',x.key.nunique(),'masks',len(x),flush=True)
    x['any_object']=(x.objects>0).astype(int)
    development(x)
    sim=x[x.panel.isin(['main','tiles'])].copy()
    for k in RAW:sim[k]=sim[k].astype(int)
    assert (sim.itp50+sim.ifn50==sim.white_gt.gt(0).astype(int)+sim.yellow_gt.gt(0).astype(int)).all()
    assert (sim.itp50==sim.white_match+sim.yellow_match).all()
    assert (sim.white_gt+sim.yellow_gt==sim.tp+sim.fn).all()
    assert (sim.white_tp+sim.yellow_tp==sim.tp).all()
    print('instance and colour conservation OK',flush=True)
    paired(sim);pooled(sim)
    print('complete')
if __name__=='__main__':run()
