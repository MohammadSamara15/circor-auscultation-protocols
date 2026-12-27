# CirCor 08 | training sensitivity targets | Colab CPU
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
    return v,L,Y,D,d,w

ORD=list(itertools.permutations(range(4)))
def name(order):return '>'.join(S[i] for i in order)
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

from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits
GOALS=[80,85,90,95]
MAIN=['All4','TV_PV','SelectedPair','PositiveOnly','FixedStage','AdaptiveStage']
CONTRASTS=[('AdaptiveStage','FixedStage'),('AdaptiveStage','All4'),('FixedStage','All4'),
 ('TV_PV','All4'),('TV_PV','AdaptiveStage'),('TV_PV','FixedStage'),('SelectedPair','TV_PV'),
 ('SelectedPair','AdaptiveStage'),('PositiveOnly','All4'),('FixedStage','PositiveOnly')]
def required(y,g):return (int(y.sum())*g+99)//100
def threshold(x,y,g):return np.sort(x[y==1])[-required(y,g)]

def tune08(A,y,D,t,g):
    need=required(y,g)
    choices=[]
    for order in ORD:
        peaks=np.maximum.accumulate(A[:,order],axis=1)
        tm=D[:,order].cumsum(1)
        grid=[-np.inf]+list(np.minimum(t,np.quantile(A[:,order[0]],[.15,.35,.55])))
        for low in itertools.combinations_with_replacement(grid,3):
            stop=peaks>=t
            stop[:,:3]|=peaks[:,:3]<np.array(low)
            stop[:,3]=True
            ix=np.arange(len(y)),stop.argmax(1)
            p=peaks[ix]>=t
            if y@p<need:continue
            sec=tm[ix]
            choices.append((loss(y,p,sec,10).mean(),sec.mean(),order,low))
    # First fixed-cost-ranked rule also meeting adaptive training constraint.
    for rank,(_,_,order,low) in enumerate(sorted(choices),1):
        lookup,_=learn(A,y,D,t,low,order,10)
        if y@play(A,order,t,low,lookup)[0]>=need:return order,low,lookup,rank
    raise ValueError('No feasible rule')

def policy_set(A,y,D,g,B):
    # B is never used in fitting, ordering, or threshold selection.
    rules={};pairs=[]
    for h in range(1,5):
        for idx in itertools.combinations(range(4),h):
            label='All4' if h==4 else '_'.join(S[i] for i in idx)
            u=A[:,idx].max(1); t=threshold(u,y,g)
            q=u>=t
            r=np.full((len(B),4),-1,int); r[:,:h]=idx
            rules[label]=(q,B[:,idx].max(1)>=t,r,t,name(idx),'',0)
            if h==2:pairs.append((int((1-y)@q),D[:,idx].sum(1).mean(),label))
    rules['SelectedPair']=rules[min(pairs)[2]]
    t=rules['All4'][3]
    order,low,lookup,rank=tune08(A,y,D,t,g)
    for label,l,m in [('PositiveOnly',[-np.inf]*3,None),('FixedStage',low,None),('AdaptiveStage',low,lookup)]:
        q,_=play(A,order,t,l,m)
        p,r=play(B,order,t,l,m)
        rules[label]=(q,p,r,t,name(order),str([float(x) for x in l]),rank)
    check(np.array_equal(rules['PositiveOnly'][1],rules['All4'][1]),'Positive-stop invariant')
    return rules

def analyze(v,Y,D,cache,verify=True):
    old=v.Campaign.eq('CC2014').to_numpy()
    new=v.Campaign.eq('CC2015').to_numpy() & ~v.person.isin(v.person[old]).to_numpy()
    check((old.sum(),Y[old].sum(),new.sum(),Y[new].sum())==(202,37,354,70),'Temporal mismatch')
    jobs=[('Temporal',0,old,new)]+[('Grouped04',i,v.fold.to_numpy()!=i,v.fold.to_numpy()==i) for i in range(1,6)]
    records=[];settings=[];scores=[];hashes={}
    for design,k,tr,te in jobs:
        check(not set(v.person[tr])&set(v.person[te]),'Participant overlap')
        path=cache/f'{design}_{k}_Phase34.npz'
        hashes[path.name]=sha(path)
        with np.load(path,allow_pickle=False) as data:A,B=data['z'],data['test']
        check(A.shape==(tr.sum(),4) and B.shape==(te.sum(),4) and np.isfinite(A).all() and np.isfinite(B).all(),'Invalid scores')
        scores.append(pd.DataFrame(dict(design=design,y=Y[te],score=B.max(1))))
        y=Y[tr]
        for goal in GOALS:
            print(design,k,'target',goal,flush=True)
            for policy,(q,p,r,t,order,low,rank) in policy_set(A,y,D[tr],goal,B).items():
                check(y@q>=required(y,goal),'Training sensitivity constraint')
                tag=dict(design=design,fold=k,target=goal,policy=policy)
                settings.append(dict(**tag,order=order,threshold=t,lower=low,rank=rank,
                    train_pos=y.sum(),train_sens=y@q/y.sum(),train_spec=1-(1-y)@q/(1-y).sum(),
                    test_pos=Y[te].sum(),test_tp=Y[te]@p,test_sens=Y[te]@p/Y[te].sum()))
                sec=elapsed(r,D[te])
                records.append(v.loc[te,['person','visit']].assign(**tag,y=Y[te],pred=p.astype(int),
                    sites=(r>=0).sum(1),audio=sec,full=D[te].sum(1),cost=loss(Y[te],p,sec,10)))
    audit=[]
    for design,g in pd.concat(scores).groupby('design'):
        a=roc_auc_score(g.y,g.score);ap=average_precision_score(g.y,g.score)
        expected={'Temporal':(.937374245472837,.8819643922089063),'Grouped04':(.9271326164874552,.8656441657976525)}
        if verify:check(np.allclose([a,ap],expected[design],atol=1e-8,rtol=0),'Step 07 automatic score mismatch')
        audit.append(dict(design=design,AUROC=a,AP=ap))
    d=pd.concat(records,ignore_index=True)
    check(not d.duplicated(['design','target','policy','visit']).any(),'Duplicate visit')
    results=[];ci=[]
    for design,block in d.groupby('design'):
        base=block.query("target==90 and policy=='All4'").sort_values('visit')
        ids=pd.factorize(base.person)[0]; n=ids.max()+1
        W=np.random.default_rng(711).multinomial(n,np.ones(n)/n,size=2000).astype(float)
        y=base.y.to_numpy();one=np.ones(len(y))
        def boot(x):return W@np.bincount(ids,weights=np.asarray(x,float))
        den=boot(one);pos=boot(y);neg=den-pos
        for goal,g in block.groupby('target'):
            sets={k:h.sort_values('visit').reset_index(drop=True) for k,h in g.groupby('policy')}
            for key,h in sets.items():
                check(np.array_equal(base.visit,h.visit),'Pairing error')
                p=h.pred.to_numpy();tp=int(y@p);fp=int((1-y)@p)
                sens=tp/y.sum();spec=1-fp/(1-y).sum()
                results.append(dict(design=design,target=goal,policy=key,n=len(y),TP=tp,FN=y.sum()-tp,
                    FP=fp,TN=(1-y).sum()-fp,sensitivity=sens,specificity=spec,
                    gap_to_target_pp=100*sens-goal,met_target=100*sens+1e-9>=goal,
                    referral=p.mean(),mean_sites=h.sites.mean(),seconds=h.audio.mean(),
                    saved_pct=100*(1-h.audio.sum()/h.full.sum()),mean_cost=h.cost.mean()))
            for x,b in CONTRASTS:
                a=sets[x];ref=sets[b];dp=a.pred-ref.pred
                row=dict(design=design,target=goal,method=x,reference=b,
                    extra_misses=int(((dp<0)&(y==1)).sum()),recovered=int(((dp>0)&(y==1)).sum()))
                for key,num,div in [('sens_pp',100*y*dp,pos),('spec_pp',-100*(1-y)*dp,neg),
                       ('seconds',a.audio-ref.audio,den),('cost',a.cost-ref.cost,den)]:
                    ok=div>0
                    lo,hi=np.percentile(boot(num)[ok]/div[ok],[2.5,97.5])
                    row[key]=num.sum()/(y.sum() if key=='sens_pp' else (1-y).sum() if key=='spec_pp' else len(y))
                    row[key+'_lo']=lo;row[key+'_hi']=hi
                row['gap_within_2pp']=abs(row['sens_pp'])<=2
                ci.append(row)
    m=pd.DataFrame(results)
    return dict(Main=m[m.policy.isin(MAIN)],AllProtocols=m,Paired=pd.DataFrame(ci),
                FoldRules=pd.DataFrame(settings),Audit=pd.DataFrame(audit)),d,hashes

def main08(root):
    v,_,Y,D,_,_=load_data(root)
    check(Y.shape==(585,) and D.shape==(585,4),"Invalid label or duration dimensions")
    cache=root/'07_Auto'/'Private'/'v1_1.6.1_1.16.3'
    check(cache.is_dir(),'Missing original step 07 cache '+str(cache))
    with threadpool_limits(limits=1):tables,d,hashes=analyze(v,Y,D,cache)
    out=root/'08_Sensitivity'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    (out/'Private').mkdir(parents=True,exist_ok=False)
    d.to_csv(out/'Private'/'Decisions.csv.gz',index=False)
    notes="""Exploratory reanalysis after inspecting both campaigns. No external validation.
Frozen Auto Phase34 margins from 07. All policies target 80/85/90/95 percent on training OOF scores.
90 is the main descriptive target. No test thresholds fitted. Achieved test sensitivity can differ.
Fixed subsets use maximum margin. SelectedPair minimizes training false positives then seconds over six pairs.
FixedStage and AdaptiveStage share thresholds and first site. As in 06, 24 orders and stagewise clearance.
New constraint: choose lowest fixed cost rule meeting target for both on training data. PositiveOnly uses that order.
Paired differences = method minus reference. Lower duration and cost favor method. pp = percentage points.
gap_within_2pp is an exploratory flag only. No equivalence inference. No filtering of results by that flag.
Percentile intervals condition on frozen predictions, 2000 paired person bootstrap draws. No multiplicity adjustment.
Zero discordance may yield zero-width intervals. Audio excludes handling. Costs hypothetical FN=10 FP=1 plus .02/20s.
AllProtocols includes 15 fixed subsets and four trained rules. No winning protocol selected on held-out data."""
    report=out/'CirCor_08_Review.zip'
    with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as z:
        for label,t in tables.items():z.writestr(label+'.csv',t.to_csv(index=False))
        z.writestr('Readme.txt',notes)
        z.writestr('Cache.json',json.dumps(hashes,indent=2))
    print(tables['Main'].query('target==90').round(4).to_string(index=False))
    print('Saved',report)
    return report
if __name__=='__main__':
    from google.colab import drive,files
    if not Path('/content/drive/MyDrive').exists():drive.mount('/content/drive')
    report=main08(Path('/content/drive/MyDrive/Healthcare_Research_Bank/CirCor_Adaptive_Study'))
    try:files.download(str(report))
    except Exception as e:print('Use the saved Drive ZIP',e)
