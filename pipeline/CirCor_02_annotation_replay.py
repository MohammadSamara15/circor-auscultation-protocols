# CirCor 02 | CPU only | annotation-based simulation, no model training
from pathlib import Path
from datetime import datetime, timezone
from itertools import combinations, permutations
import json, zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import matplotlib.pyplot as plt

def simulate(src,out):
    meta=json.loads((src/'Summary.json').read_text())
    assert meta['status']=='TECHNICAL_CHECKS_PASSED'
    assert meta['archive_sha256']=='8c8126c36f3b566b898a4d16f78e2370790fe2eec85a0ac30f7cb2109b23616d'
    d=pd.read_csv(src/'Private/visits.csv')
    a=pd.read_csv(src/'Private/audio_index.csv')
    assert d.visit.is_unique and len(d)==942 and len(a)==3163
    x=d[d.four & d.Murmur.isin(['Present','Absent'])].reset_index(drop=True)
    y=x.Murmur.eq('Present').to_numpy()
    n=len(x)
    assert (n,y.sum(),x.person.nunique())==(585,120,556)
    sites=['AV','MV','PV','TV']
    audio=a[a.site.isin(sites)]
    def durations(frame):
        t=frame.groupby(['visit','site']).seconds.sum().unstack().loc[x.visit,sites].to_numpy()
        assert np.isfinite(t).all() and (t>0).all()
        return t
    t=durations(audio[audio['take']==1])
    t_all=durations(audio)
    assert np.allclose(t.sum(1),x.first_take_seconds)
    hit=np.array([[s in h.split('+') for s in sites] for h in x.heard.fillna('')])
    assert np.array_equal(hit.any(1),y)
    out.mkdir(parents=True,exist_ok=False)
    tables={}
    sel=[]
    for flag,g in d.groupby('four'):
        sel.append(dict(complete=flag,visits=len(g),people=g.person.nunique(),
            present=g.Murmur.eq('Present').sum(),absent=g.Murmur.eq('Absent').sum(),
            unknown=g.Murmur.eq('Unknown').sum(),unknown_pct=100*g.Murmur.eq('Unknown').mean(),
            present_pct_known=100*g.loc[g.known,'Murmur'].eq('Present').mean()))
    tables['Eligibility']=pd.DataFrame(sel)
    tables['Composition']=pd.concat([d.groupby(['four',c],dropna=False).size().rename('visits').reset_index().rename(columns={c:'level'}).assign(variable=c) for c in ['Age','Sex','Campaign','Outcome']],ignore_index=True)
    # Each row has four columns: annotation hit, sites, first-take seconds, all-take seconds.
    def replay(order,stop):
        idx=list(order)
        h=hit[:,idx]
        use=np.ones_like(h)
        if stop: use[:,1:]=~np.maximum.accumulate(h[:,:-1],axis=1)
        return np.column_stack([h.any(1),use.sum(1),(use*t[:,idx]).sum(1),(use*t_all[:,idx]).sum(1)])
    def metrics(name,r):
        return dict(policy=name,covered=int(r[:,0].sum()),missed=int(y.sum()-r[:,0].sum()),
            coverage_pct=100*r[y,0].mean(),mean_sites=r[:,1].mean(),
            sites_saved_pct=100*(1-r[:,1].mean()/4),mean_seconds=r[:,2].mean(),
            audio_saved_pct=100*(1-r[:,2].sum()/t.sum()),
            all_takes_saved_pct=100*(1-r[:,3].sum()/t_all.sum()))
    def label(o): return '+'.join(sites[i] for i in o)
    subsets={k:{label(o):replay(o,False) for o in combinations(range(4),k)} for k in range(1,5)}
    orders=list(permutations(range(4)))
    seq={label(o):replay(o,True) for o in orders}
    tables['Fixed15']=pd.DataFrame([metrics(l,r) for pool in subsets.values() for l,r in pool.items()])
    tables['Stop24']=pd.DataFrame([metrics(l,r) for l,r in seq.items()]).sort_values('mean_sites')
    tables['Capped96']=pd.DataFrame([dict(order=label(o),cap=k,**metrics(label(o[:k]),replay(o[:k],True))) for o in orders for k in range(1,5)])
    assert all(r[:,0].sum()==120 and (r[~y,1]==4).all() for r in seq.values())
    # Choose comparators on training people only. Break exact ties alphabetically.
    folds=np.zeros(n,int)
    picks=[]
    pools={**{f'Fixed{k}':p for k,p in subsets.items()},'StopSites':seq,'StopAudio':seq}
    pooled={key:np.zeros((n,4)) for key in pools}
    for f,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=711).split(x,y,x.person),1):
        assert not set(x.person.iloc[tr]) & set(x.person.iloc[te])
        folds[te]=f
        for key,pool in pools.items():
            def score(l):
                r=pool[l][tr]
                if key.startswith('Fixed'): return (-r[:,0].sum(),r[:,2].sum(),l)
                return (r[:,1 if key=='StopSites' else 2].sum(),l)
            best=min(pool,key=score)
            pooled[key][te]=pool[best][te]
            picks.append(dict(fold=f,policy=key,selected=best,test_visits=len(te),test_positive=y[te].sum()))
    assert folds.min()>0
    x[['person','visit']].assign(fold=folds).to_csv(out/'Private_folds.csv',index=False)
    tables['Choices']=pd.DataFrame(picks)
    pooled['PV+TV']=subsets[2]['PV+TV']
    pooled['TV']=subsets[1]['TV']
    tables['GroupedCV']=pd.DataFrame([metrics(l,r) for l,r in pooled.items()])
    fig,ax=plt.subplots(figsize=(8,5))
    for sheet,title in [('Fixed15','Fixed subsets'),('Capped96','Stop at first annotated hit or cap')]:
        q=tables[sheet]
        ax.scatter(q.mean_sites,q.coverage_pct,label=title,alpha=.65)
    ax.set(xlabel='Mean sites per visit',ylabel='Positive visits covered (%)',title='CirCor | Descriptive annotation replay')
    ax.legend(loc='lower right',fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'Coverage.png',dpi=220)
    plt.close(fig)
    notes="""Exploratory annotation replay only. No acoustic predictions or clinical sensitivity estimates.
Complete visits with known labels only. Positive coverage denominator 120. Workload denominator 585.
Fixed subsets always acquire all listed sites. Sequential policies stop at the first annotated hit or the cap.
No hit by the cap counts as uncovered for positive visits. No evidence for reliable negative stopping is inferred.
Audio duration excludes setup and movement. First takes are primary. All takes are a workload sensitivity analysis.
Site annotations apply to the visit-site, not necessarily to each take. Missing sites are not negative.
Full-cohort rankings are descriptive. GroupedCV pools held-out visits after training-fold selection.
Fixed k maximizes coverage then minimizes audio. StopSites minimizes site count. StopAudio minimizes audio.
Ties use alphabetical order. TV and PV+TV are descriptive benchmarks identified after data inspection.
Five person-grouped folds, seed 711. Counts are visits unless specified. No independent validation.
"""
    book=out/'CirCor_02.xlsx'
    with pd.ExcelWriter(book,engine='openpyxl') as w:
        for name,df in tables.items():
            df.round(5).to_excel(w,sheet_name=name,index=False)
            ws=w.sheets[name]
            ws.freeze_panes='B2'
            ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]: ws.column_dimensions[cell.column_letter].width=max(18,len(cell.value)+3)
    report=out/'CirCor_02_Review.zip'
    with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as z:
        for p in [book,out/'Coverage.png']: z.write(p,p.name)
        z.writestr('Readme.txt',notes)
        for name,df in tables.items(): z.writestr(name+'.csv',df.to_csv(index=False))
    print(tables['GroupedCV'].round(3).to_string(index=False))
    print('Saved:',report)
    return report

def main():
    from google.colab import drive,files
    if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
    root=Path('/content/drive/MyDrive/Healthcare_Research_Bank/CirCor_Adaptive_Study')
    runs=sorted(p.parent for p in (root/'01_Audit').glob('*/Summary.json'))
    if not runs: raise FileNotFoundError('Run CirCor 01 first. Missing audit under '+str(root))
    print('Reading',runs[-1])
    report=simulate(runs[-1],root/'02_Simulation'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    try: files.download(str(report))
    except Exception as e: print('Use saved Drive ZIP',e)
if __name__=='__main__': main()
