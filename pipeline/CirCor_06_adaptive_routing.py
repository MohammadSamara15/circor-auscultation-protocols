# CirCor 06 | CPU | conditional on Phase34 scores, no audio refit
import numpy as np, pandas as pd, hashlib, json, zipfile, itertools
from pathlib import Path
from datetime import datetime, timezone
S=['TV','PV','AV','MV']
EXPECTED={'Private_folds.csv': '1017e4e1125f7710ec715e344b72c784209f28229eeb6bbca72cd71acbe95fad', 'features.csv': 'ac3d1b73426a2b036b54b1130bf80a1474bcb3391b97be6c96acd486f15d3a02', 'targets.csv': '77a4b112e1a1459251b53c8cd5d2f0f762389c6089767507296224e769b9e10f', 'visits.csv': '961db436be0e1a5e1b3d88681f0f8be1b23564d3386a5fe1a04d4f97c1306bd7', 'audio_index.csv': 'df4fa4f6a9b7a7969b8c1113951cef4685128c685f36b0bd1647cbceccca50db'}
FOLD_HASH=EXPECTED['Private_folds.csv']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(ok,msg):
    if not ok: raise ValueError(msg)

def load_data(root):
    def latest(folder,file):
        paths=sorted((root/folder).glob('*/Private/'+file))
        check(paths,'Missing '+folder+' / '+file)
        return paths[-1].parent
    a=latest('01_Audit','visits.csv')
    f=latest('03_Features','features.csv')
    print('Inputs',a,f)
    paths=[f/'Private_folds.csv',f/'features.csv',f/'targets.csv',a/'visits.csv',a/'audio_index.csv']
    check(sha(paths[0])==FOLD_HASH,'Unexpected CirCor 03 fold file. Check selected run before training.')
    folds,x,l,d,w=[pd.read_csv(q) for q in paths]
    cols=[c for c in x if c.startswith(('qc_','time_','spec_','mfcc_','haar_'))]
    check(len(cols)==59 and len(x)==len(l)==2340,'Wrong feature export')
    keys=['visit','site']
    r=x[keys+cols].merge(l,on=keys,validate='1:1').merge(folds,on=['visit','person','fold'],validate='m:1')
    r=r.merge(d[['visit','person','Campaign','Murmur']],on=['visit','person','Murmur'],validate='m:1')
    r=r.merge(w.loc[w['take']==1,keys+['seconds','pcm_hash']],on=keys,validate='1:1')
    check(len(r)==2340 and r.groupby('pcm_hash').person.nunique().max()==1,'Merge or duplicate failure')
    check(r.groupby('person').fold.nunique().max()==1 and r.person.nunique()==556,'Invalid grouping')
    v=r.drop_duplicates('visit').sort_values('visit').reset_index(drop=True)
    check(len(v)==585 and v.Murmur.isin(['Present','Absent']).all(),'Invalid visits')
    r=r.set_index(keys).loc[pd.MultiIndex.from_product([v.visit,S])]
    X=r[cols].to_numpy(float).reshape(-1,4,59)
    X=np.concatenate([X,np.tile(np.eye(4),(len(v),1,1))],axis=2)
    L=r.annotated_site.to_numpy(int).reshape(-1,4)
    Y=v.Murmur.eq('Present').to_numpy(int)
    D=r.seconds.to_numpy(float).reshape(-1,4)
    check(np.isfinite(X).all() and np.isfinite(D).all() and (D>0).all(),'Invalid inputs')
    check(np.array_equal(L.max(1),Y) and Y.sum()==120,'Labels inconsistent')
    check({p.name:sha(p) for p in paths}==EXPECTED,'Inputs differ from CirCor 04. Restore original exports.')
    return v,X,L,Y,D,cols

ORD=list(itertools.permutations(range(4)))
def name(order):return '>'.join(S[i] for i in order)
def cutoff(score,y):
    a=score[y==1]
    return np.sort(a)[::-1][(9*len(a)+9)//10-1]

def play(P,order,t,low,lookup=None):
    # Only observed columns are consulted. Route first, attach time and truth afterwards.
    n=len(P); route=np.full((n,4),-1,int)
    active=np.arange(n); nxt=np.full(n,order[0],int)
    peak=np.full(n,-np.inf); mask=np.zeros(n,int)
    for h in range(4):
        j=nxt[active]
        route[active,h]=j
        mask[active]|=1<<j
        peak[active]=np.maximum(peak[active],P[active,j])
        if h==3:break
        active=active[(peak[active]<t)&(peak[active]>=low[h])]
        if not len(active):break
        if lookup is None:nxt[active]=order[h+1]
        else:
            for m in np.unique(mask[active]):
                ids=active[mask[active]==m]
                edges,actions=lookup[m]
                nxt[ids]=actions[np.searchsorted(edges,peak[ids],side='right')]
    return peak>=t,route

def elapsed(route,D):
    return np.where(route>=0,D[np.arange(len(D))[:,None],route],0).sum(1)
def loss(y,p,audio,fn):
    return fn*y*(~p)+(1-y)*p+.02*audio/20

def learn(P,y,D,t,low,order,fn):
    # Finite-horizon conditional expected loss, 3 training quantile bins, 20 pseudo-observations.
    # Stop decisions are shared with the fixed comparator. Estimate the best continuation only.
    value={}; lookup={}; log=[]
    for size in [4,3,2,1]:
        for subset in itertools.combinations(range(4),size):
            m=sum(1<<i for i in subset)
            peak=P[:,subset].max(1)
            v=np.where(peak>=t,1-y,fn*y).astype(float)
            if size<4:
                go=(peak<t)&(peak>=low[size-1])
                options=[i for i in order if i not in subset]
                costs=np.stack([value[m|(1<<i)]+.02*D[:,i]/20 for i in options],1)
                edges=np.unique(np.quantile(peak[go],[1/3,2/3])) if go.sum()>=45 else np.array([])
                bins=np.searchsorted(edges,peak,side='right')
                prior=costs[go].mean(0) if go.any() else costs.mean(0)
                acts=[]
                for b in range(len(edges)+1):
                    ids=go&(bins==b)
                    q=(costs[ids].sum(0)+20*prior)/(ids.sum()+20)
                    best=q.argmin();acts.append(options[best])
                    v[ids]=costs[ids,best]
                    log.append(dict(observed=name(subset),bin=b,count=int(ids.sum()),next_site=S[options[best]],
                        estimated_advantage_vs_fixed=float(q[0]-q[best]),edges=str(edges.tolist())))
                lookup[m]=(edges,np.array(acts))
            value[m]=v
    return lookup,log

def tune(A,y,D,t,fn):
    # All 24 orders, 20 nondecreasing clearance schedules per order (including never).
    best=None
    ref=A.max(1)>=t
    for order in ORD:
        peaks=np.maximum.accumulate(A[:,order],axis=1)
        times=D[:,order].cumsum(1)
        grid=[-np.inf]+list(np.minimum(t,np.quantile(A[:,order[0]],[.15,.35,.55])))
        for low in itertools.combinations_with_replacement(grid,3):
            stop=peaks>=t
            stop[:,:3]|=peaks[:,:3]<np.array(low)
            stop[:,3]=True
            idx=stop.argmax(1)
            p=peaks[np.arange(len(y)),idx]>=t
            if (y*(ref & ~p)).sum()>int(.025*y.sum()):continue
            sec=times[np.arange(len(y)),idx]
            key=(loss(y,p,sec,fn).mean(),sec.mean(),order,low)
            if best is None or key<best:best=key
    return best[2:]

def evaluate(v,Y,D,cache):
    old=v.Campaign.eq('CC2014').to_numpy()
    new=v.Campaign.eq('CC2015').to_numpy() & ~v.person.isin(v.person[old]).to_numpy()
    check((old.sum(),Y[old].sum(),new.sum(),Y[new].sum())==(202,37,354,70),'Temporal mismatch')
    jobs=[('Temporal',0,old,new)]+[('Grouped04',i,v.fold.to_numpy()!=i,v.fold.to_numpy()==i) for i in range(1,6)]
    records=[];logs=[];settings=[]
    for design,k,tr,te in jobs:
        print(design,k,flush=True)
        check(not set(v.person[tr])&set(v.person[te]),'Participant overlap')
        with np.load(cache/f'{design}_{k}_Phase34.npz',allow_pickle=False) as data:
            A,B=data['z'],data['test']
        check(A.shape==(tr.sum(),4) and B.shape==(te.sum(),4) and np.isfinite(A).all() and np.isfinite(B).all(),'Invalid Phase34 scores')
        y=Y[tr]; t=cutoff(A.max(1),y)
        for fn in (10,5,20):
            tag=dict(design=design,fold=k,FN_cost=fn)
            order,low=tune(A,y,D[tr],t,fn)
            lookup,log=learn(A,y,D[tr],t,low,order,fn)
            logs.extend([{**tag,**row} for row in log])
            settings.append(dict(**tag,order=name(order),t=t,low1=low[0],low2=low[1],low3=low[2]))
            base=np.tile(np.arange(4),(te.sum(),1))
            def record(policy,p,r):
                check(all(len(set(q[q>=0]))==(q>=0).sum() for q in r),'Repeated action')
                audio=elapsed(r,D[te])
                df=v.loc[te,['person','visit']].copy()
                records.append(df.assign(**tag,policy=policy,y=Y[te],pred=p.astype(int),sites=(r>=0).sum(1),
                    route=[name(row[row>=0]) for row in r],audio=audio,full=D[te].sum(1),cost=loss(Y[te],p,audio,fn)))
            record('All4',B.max(1)>=t,base)
            pair=base.copy();pair[:,2:]=-1
            record('TV_PV',B[:,:2].max(1)>=cutoff(A[:,:2].max(1),y),pair)
            record('PositiveOnly',*play(B,order,t,[-np.inf]*3))
            record('FixedStage',*play(B,order,t,low))
            record('AdaptiveStage',*play(B,order,t,low,lookup))
    d=pd.concat(records,ignore_index=True)
    check(not d.duplicated(['design','FN_cost','policy','visit']).any(),'Duplicate prediction')
    tables={'Rules':pd.DataFrame(settings),'Actions':pd.DataFrame(logs)}
    metrics=[]; contrasts=[]
    for (design,fn),group in d.groupby(['design','FN_cost']):
        tag=dict(design=design,FN_cost=fn)
        sets={p:g.sort_values('visit').reset_index(drop=True) for p,g in group.groupby('policy')}
        for policy,g in sets.items():
            y,p=g.y.values,g.pred.values
            tp=int(y@p);fp=int((1-y)@p)
            metrics.append(dict(**tag,policy=policy,n=len(g),positive=y.sum(),TP=tp,FP=fp,FN=y.sum()-tp,
                sensitivity=tp/y.sum(),specificity=1-fp/(1-y).sum(),referral=p.mean(),mean_sites=g.sites.mean(),
                seconds=g.audio.mean(),saved_pct=100*(1-g.audio.sum()/g.full.sum()),mean_cost=g.cost.mean()))
        a=sets['AdaptiveStage']
        ids=pd.factorize(a.person)[0]
        rng=np.random.default_rng(711)
        w=rng.multinomial(ids.max()+1,np.full(ids.max()+1,1/(ids.max()+1)),size=2000).astype(float)
        y=a.y.values
        def sums(vec):return np.bincount(ids,weights=np.asarray(vec,float))
        for baseline in ['FixedStage','All4','TV_PV','PositiveOnly']:
            b=sets[baseline]
            check(a.visit.equals(b.visit),'Unpaired visits')
            compare=dict(**tag,baseline=baseline,route_change_pct=100*(a.route!=b.route).mean(),
                extra_misses=int(((a.pred==0)&(b.pred==1)&(a.y==1)).sum()),
                recovered=int(((a.pred==1)&(b.pred==0)&(a.y==1)).sum()))
            for key,num,den in [('seconds',a.audio-b.audio,np.ones(len(y))),('cost',a.cost-b.cost,np.ones(len(y))),
                    ('sens_pp',100*(a.pred-b.pred)*y,y),('spec_pp',100*(b.pred-a.pred)*(1-y),1-y)]:
                nd=w@np.column_stack([sums(num),sums(den)])
                ok=nd[:,1]>0
                ci=np.percentile(nd[ok,0]/nd[ok,1],[2.5,97.5])
                compare[key]=np.sum(num)/np.sum(den)
                compare[key+'_lo'],compare[key+'_hi']=ci
            contrasts.append(compare)
    tables['Metrics']=pd.DataFrame(metrics)
    tables['Paired']=pd.DataFrame(contrasts)
    tables['Routes']=d.groupby(['design','FN_cost','policy','route']).size().reset_index(name='visits')
    return tables,d

def main06(root):
    v,_,_,Y,D,_=load_data(root)
    cache=root/'05_Diagnostics'/'Private'/'fits_v1_1.6.1'
    check(cache.exists(),'Missing original Phase34 caches: '+str(cache))
    tables,d=evaluate(v,Y,D,cache)
    # Reconcile the threshold with the original submitted report.
    for design,tp,fp in [('Grouped04',111,144),('Temporal',68,169)]:
        q=tables['Metrics'].query("policy=='All4' and FN_cost==10 and design==@design").iloc[0]
        check(q.TP==tp and q.FP==fp,'All4 counts differ from 05. Check cache alignment.')
    out=root/'06_Adaptive'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    (out/'Private').mkdir(parents=True)
    d.to_csv(out/'Private'/'Predictions.csv.gz',index=False)
    notes="""Exploratory. Prior results from both campaigns informed Phase34 selection. TSV segmentation required.
Uses frozen 05 training OOF and held-out Phase34 margins. 2015 has been examined before.
All4 referral cutoff targets 90% training sensitivity. TV_PV has its own training cutoff.
PositiveOnly, FixedStage and AdaptiveStage use the same first site and positive cutoff.
FixedStage searches 24 orders and stage-specific lower thresholds with a 2.5 pp training loss cap.
AdaptiveStage shares these thresholds and changes only continuation choices using binned backward induction.
Its training/test sensitivity is not guaranteed. FixedStage is the main comparator to isolate routing.
Actions lists training estimates of cost advantage relative to the first remaining site in fixed order.
Costs are hypothetical: FP=1, FN=10 (5 and 20 sensitivity scenarios), audio=0.02 per 20 seconds.
Audio durations omit handling and segmentation. Paired differences = adaptive minus baseline.
Percentile intervals resample people 2000 times conditional on fitted predictions. No retraining or noninferiority claim.
Zero observed discordance can produce degenerate intervals. Do not interpret as proof of equivalence."""
    report=out/'CirCor_06_Review.zip'
    with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as z:
        for key,df in tables.items():z.writestr(key+'.csv',df.to_csv(index=False))
        z.writestr('Readme.txt',notes)
        z.writestr('Cache.json',json.dumps({p.name:sha(p) for p in cache.glob('*_Phase34.npz')},indent=2))
    print(tables['Metrics'].query('FN_cost==10').round(4).to_string(index=False))
    print('Saved',report)
    return report
if __name__=='__main__':
    from google.colab import drive,files
    if not Path('/content/drive/MyDrive').exists():drive.mount('/content/drive')
    report=main06(Path('/content/drive/MyDrive/Healthcare_Research_Bank/CirCor_Adaptive_Study'))
    try:files.download(str(report))
    except Exception as e:print('Use saved Drive ZIP',e)
