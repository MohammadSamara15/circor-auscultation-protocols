# CirCor 11 | training sensitivity targets | Colab CPU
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
            rules[label]=(q,B[:,idx].max(1)>=t,r,t,name(idx),'',0,np.tile(r[0],(len(A),1)))
            if h==2:pairs.append((int((1-y)@q),D[:,idx].sum(1).mean(),label))
    rules['SelectedPair']=rules[min(pairs)[2]]
    t=rules['All4'][3]
    order,low,lookup,rank=tune08(A,y,D,t,g)
    for label,l,m in [('PositiveOnly',[-np.inf]*3,None),('FixedStage',low,None),('AdaptiveStage',low,lookup)]:
        q,rt=play(A,order,t,l,m)
        p,r=play(B,order,t,l,m)
        rules[label]=(q,p,r,t,name(order),str([float(x) for x in l]),rank,rt)
    check(np.array_equal(rules['PositiveOnly'][1],rules['All4'][1]),'Positive-stop invariant')
    return rules


CACHE={'Temporal_0_Phase34.npz': '23ee1fafe44d836c74f1435eaae0716818f638cf7fe440d0a91b143b9160b335', 'Grouped04_1_Phase34.npz': '222cae404e72a688121847ab150aba8deab23eefd944590f2d077c626e8ffe0c', 'Grouped04_2_Phase34.npz': '70426f9a6e3535c54deaf9cc18a47bb8c58c243a0424487a03283aeff7848449', 'Grouped04_3_Phase34.npz': '4c237370f8bd8ccbca47956656ceba56a29faa963050014d08562b8eacdd8885', 'Grouped04_4_Phase34.npz': '7123af62160b27713881d9cf80053efa4f843c9545db9ddd041aa27edfe413a6', 'Grouped04_5_Phase34.npz': '5da806c014cdfe468f56782129de17c475d5fcac409026519f245be2be39b97a'}
REF=[['Grouped04', 80, 'AdaptiveStage', 98, 40, 58.805141880341885], ['Grouped04', 80, 'All4', 98, 45, 88.57747692307693], ['Grouped04', 80, 'FixedStage', 98, 40, 58.78071794871795], ['Grouped04', 80, 'PositiveOnly', 98, 45, 75.9583452991453], ['Grouped04', 80, 'SelectedPair', 97, 42, 44.05486495726496], ['Grouped04', 80, 'TV_PV', 97, 42, 44.05486495726496], ['Grouped04', 85, 'AdaptiveStage', 105, 76, 56.38022564102564], ['Grouped04', 85, 'All4', 105, 84, 88.57747692307693], ['Grouped04', 85, 'FixedStage', 105, 75, 56.37992478632479], ['Grouped04', 85, 'PositiveOnly', 105, 84, 72.09580854700855], ['Grouped04', 85, 'SelectedPair', 102, 79, 44.149005128205125], ['Grouped04', 85, 'TV_PV', 101, 86, 44.05486495726496], ['Grouped04', 90, 'AdaptiveStage', 106, 102, 53.38959316239316], ['Grouped04', 90, 'All4', 106, 120, 88.57747692307693], ['Grouped04', 90, 'FixedStage', 106, 105, 53.37884444444445], ['Grouped04', 90, 'PositiveOnly', 106, 120, 68.82270085470086], ['Grouped04', 90, 'SelectedPair', 105, 146, 44.52135384615385], ['Grouped04', 90, 'TV_PV', 111, 162, 44.05486495726496], ['Grouped04', 95, 'AdaptiveStage', 114, 217, 46.57971965811966], ['Grouped04', 95, 'All4', 115, 245, 88.57747692307693], ['Grouped04', 95, 'FixedStage', 114, 214, 47.41062564102564], ['Grouped04', 95, 'PositiveOnly', 115, 245, 56.7903452991453], ['Grouped04', 95, 'SelectedPair', 113, 242, 44.13915897435898], ['Grouped04', 95, 'TV_PV', 116, 262, 44.05486495726496], ['Temporal', 80, 'AdaptiveStage', 64, 75, 49.359683615819215], ['Temporal', 80, 'All4', 67, 86, 74.67077966101695], ['Temporal', 80, 'FixedStage', 64, 75, 49.359683615819215], ['Temporal', 80, 'PositiveOnly', 67, 86, 58.426802259887005], ['Temporal', 80, 'SelectedPair', 65, 42, 37.20311864406779], ['Temporal', 80, 'TV_PV', 65, 42, 37.20311864406779], ['Temporal', 85, 'AdaptiveStage', 64, 95, 45.89030508474577], ['Temporal', 85, 'All4', 67, 111, 74.67077966101695], ['Temporal', 85, 'FixedStage', 64, 95, 47.09898305084746], ['Temporal', 85, 'PositiveOnly', 67, 111, 55.99439548022599], ['Temporal', 85, 'SelectedPair', 63, 104, 38.08700564971751], ['Temporal', 85, 'TV_PV', 65, 82, 37.20311864406779], ['Temporal', 90, 'AdaptiveStage', 65, 137, 41.603661016949154], ['Temporal', 90, 'All4', 68, 165, 74.67077966101695], ['Temporal', 90, 'FixedStage', 65, 140, 41.08040677966102], ['Temporal', 90, 'PositiveOnly', 68, 165, 49.51602259887005], ['Temporal', 90, 'SelectedPair', 66, 103, 37.20311864406779], ['Temporal', 90, 'TV_PV', 66, 103, 37.20311864406779], ['Temporal', 95, 'AdaptiveStage', 65, 175, 36.44763841807909], ['Temporal', 95, 'All4', 68, 200, 74.67077966101695], ['Temporal', 95, 'FixedStage', 65, 168, 37.379344632768365], ['Temporal', 95, 'PositiveOnly', 68, 200, 45.73328813559322], ['Temporal', 95, 'SelectedPair', 65, 170, 38.08700564971751], ['Temporal', 95, 'TV_PV', 66, 127, 37.20311864406779]]
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
POL=['All4','TV','TV_PV','SelectedPair','PositiveOnly','FixedStage','AdaptiveStage']
K=len(POL)
GRID=np.arange(70,100)
SC=list(itertools.product([85,90,95],[2,5,10,20,50,100],[0,.01,.02,.05,.1,.25],[.05,.1,.2,.3]))
def objective(rate,fn,c,p):
    se,sp,pos,neg=np.moveaxis(rate,-1,0)
    return p*fn*(1-se)+(1-p)*(1-sp)+c*(p*pos+(1-p)*neg)/20
def envelope(r):
    se,sp=r[:,:,0],r[:,:,1]
    vals={}
    for goal in (85,90,95):
        e=np.where(se>=goal/100,sp,-np.inf).max(1)
        vals['spec_min_'+str(goal)]=np.where(np.isfinite(e),e,np.nan)
    # Exact step-envelope integral, no extrapolation beyond attained sensitivity.
    ix=np.argsort(-se,axis=1)
    s=np.take_along_axis(se,ix,axis=1)
    v=np.maximum.accumulate(np.take_along_axis(sp,ix,axis=1),axis=1)
    for lo in (80,85):
        u=np.clip(s,lo/100,.95)
        widths=u-np.c_[u[:,1:],np.full(len(u),lo/100)]
        area=(widths*v).sum(1)/(.95-lo/100)
        vals[f'pAUC_{lo}_95']=np.where(s[:,0]>=.95,area,np.nan)
    return vals
def stat(x):
    a=x[1:];a=a[np.isfinite(a)]
    l,h=np.percentile(a,[2.5,97.5]) if len(a) else (np.nan,np.nan)
    return dict(estimate=x[0],lower=l,upper=h,boot_defined=len(a),defined_fraction=len(a)/(len(x)-1))
def run_design(design,v,Y,D,cache,B=2000,verify=True):
    if design=='Temporal':
        tr=v.Campaign.eq('CC2014').to_numpy()
        te=v.Campaign.eq('CC2015').to_numpy() & ~v.person.isin(v.person[tr]).to_numpy()
        assert (tr.sum(),Y[tr].sum(),te.sum(),Y[te].sum())==(202,37,354,70)
        jobs=[(0,tr,te)]
    else:jobs=[(i,v.fold.values!=i,v.fold.values==i) for i in range(1,6)]
    ids=pd.factorize(v.person)[0]
    testidx=np.concatenate([np.flatnonzero(te) for _,_,te in jobs])
    assert len(np.unique(testidx))==len(testidx)
    eligible=np.unique(ids[testidx]);n=len(eligible)
    w=np.zeros((B+1,len(v)),float)
    w[0,testidx]=1
    w[1:,testidx]=np.random.default_rng(711).multinomial(n,np.ones(n)/n,size=B)[:,np.searchsorted(eligible,ids[testidx])]
    den=np.stack([w@Y,w@(1-Y)],1)
    assert den.min()>0
    denom=den[:,[0,1,0,1]]
    parts=[];fitlog=[];audit=[];train=[]
    for k,tr,te in jobs:
        print(design,'fold',k,flush=True)
        check(not set(ids[tr])&set(ids[te]),'Person overlap')
        f=cache/f'{design}_{k}_Phase34.npz'
        if verify:check(sha(f)==CACHE[f.name],'Incorrect step 07 cache '+str(f))
        with np.load(f,allow_pickle=False) as q:A,T=q['z'],q['test']
        assert A.shape==(tr.sum(),4) and T.shape==(te.sum(),4) and np.isfinite(A).all() and np.isfinite(T).all()
        y=Y[tr]; u=Y[te]
        scores=np.empty((K,len(GRID),4,te.sum()))
        rates=np.empty((K,len(GRID),4))
        for j,g in enumerate(GRID):
            rules=policy_set(A,y,D[tr],int(g),T)
            for i,key in enumerate(POL):
                q,p,r,t,order,low,rank,rt=rules[key]
                assert y@q>=required(y,int(g))
                s=elapsed(rt,D[tr]); b=elapsed(r,D[te])
                rates[i,j]=[q[y==1].mean(),1-q[y==0].mean(),s[y==1].mean(),s[y==0].mean()]
                scores[i,j]=[p*u,(~p)*(1-u),b*u,b*(1-u)]
                fitlog.append(dict(design=design,fold=k,policy=key,goal=g,t=t,order=order,lower=low,
                       train_sens=rates[i,j,0],train_spec=rates[i,j,1],train_pos_seconds=rates[i,j,2],train_neg_seconds=rates[i,j,3]))
        parts.append((w[:,te]@scores.reshape(-1,te.sum()).T).reshape(B+1,K,len(GRID),4))
        train.append(rates)
    sums=sum(parts)
    full=sums/denom[:,None,None,:]
    pts=[]; matched=[]; pairs=[]; curves=[]
    ev={}
    for i,key in enumerate(POL):
        ev[key]=envelope(full[:,i])
        for j,g in enumerate(GRID):
            se,sp,spost,sneg=full[0,i,j]
            sec=sums[0,i,j,2:].sum()/len(testidx)
            pts.append(dict(design=design,policy=key,goal=g,sens=se,spec=sp,seconds=sec,sec_pos=spost,sec_neg=sneg))
        for metric,x in ev[key].items():
            best={}
            if metric.startswith('spec'):
                target=int(metric[-2:])/100
                feasible=[r for r in pts if r['policy']==key and r['sens']>=target]
                if feasible:
                    pick=min(feasible,key=lambda r:(-r['spec'],r['seconds'],r['goal']))
                    best=dict(actual_sens=pick['sens'],goal=pick['goal'],seconds=pick['seconds'])
            matched.append(dict(design=design,policy=key,metric=metric,**stat(x),**best))
        for a in np.arange(800,951)/1000:
            q=full[0,i];f=q[:,0]>=a
            curves.append(dict(design=design,policy=key,min_sens=a,best_spec=q[f,1].max() if f.any() else np.nan))
    for x,ref in [('AdaptiveStage','FixedStage'),('AdaptiveStage','TV_PV'),('FixedStage','TV_PV'),('TV_PV','All4'),('FixedStage','All4'),('AdaptiveStage','SelectedPair')]:
        for m in ev[x]:pairs.append(dict(design=design,method=x,reference=ref,metric=m,**stat(ev[x][m]-ev[ref][m])))
    points=pd.DataFrame(pts)
    if verify:
        for d,g,key,tp,fp,sec in REF:
            if d!=design:continue
            r=points[(points.goal==g)&(points.policy==key)].iloc[0]
            check(np.allclose([r.sens*den[0,0],(1-r.spec)*den[0,1],r.seconds],[tp,fp,sec]),'08 discrepancy '+str((d,g,key)))
    # Empirical nondominance in 3 objectives: higher sens/spec, shorter duration.
    features=points[['sens','spec','seconds']].values*[1,1,-1]
    points['pareto']=[not ((features>=row-1e-10).all(1)&(features>row+1e-10).any(1)).any() for row in features]
    scenarios=[];selector=[];choices=[]
    for goal,fn,c,p in SC:
        tag=dict(design=design,constraint=goal,FN_cost=fn,audio_cost_per_20s=c,prevalence=p)
        held=np.zeros((B+1,K,4));selected=np.zeros((B+1,4));mix=[];goals=[]
        for (k,_,_),rates,part in zip(jobs,train,parts):
            lossgrid=objective(rates,fn,c,p)
            feasible=rates[:,:,0]>=goal/100-1e-12
            values=np.where(feasible,lossgrid,np.inf)
            sel=values.argmin(1)
            best=values[np.arange(K),sel]
            check(np.isfinite(best).all(),'No feasible training rule')
            # Tied grid targets use the first (lowest) nominal goal. Policy ties retained.
            ix=np.flatnonzero(best<=best.min()+1e-10)
            idx=int(ix[0])
            contribution=part[:,np.arange(K),sel,:]
            held+=contribution
            selected+=contribution[:,idx,:]
            mix.append(POL[idx]);goals.append(GRID[sel])
            choices.append(dict(**tag,fold=k,train_policy=POL[idx],training_ties='|'.join(POL[ii] for ii in ix),
                **{key:int(GRID[sel[ii]]) for ii,key in enumerate(POL)}))
        held/=denom[:,None,:];selected/=denom
        val=objective(held,fn,c,p)
        ok=held[:,:,0]>=goal/100-1e-12
        capped=np.where(ok,val,np.inf)
        tied=ok & (capped<=capped.min(1,keepdims=True)+1e-10)
        feasible_any=ok.any(1)
        share=tied/np.maximum(1,tied.sum(1,keepdims=True))
        uncon=val<=val.min(1,keepdims=True)+1e-10
        unshare=uncon/uncon.sum(1,keepdims=True)
        for i,key in enumerate(POL):
            se,sp,ap,an=held[0,i]
            scenarios.append(dict(**tag,policy=key,fold_goals='|'.join(map(str,np.array(goals)[:,i])),sens=se,spec=sp,
                seconds=p*ap+(1-p)*an,loss=val[0,i],met=ok[0,i],win_share=share[0,i],
                boot_meets=ok[1:,i].mean(),boot_best_feasible=share[1:,i].mean(),
                boot_best_cost_only=unshare[1:,i].mean(),boot_none_feasible=1-feasible_any[1:].mean()))
        se,sp,ap,an=selected[0]
        selector.append(dict(**tag,training_choices='|'.join(mix),sens=se,spec=sp,met=se>=goal/100-1e-12,
            seconds=p*ap+(1-p)*an,loss=objective(selected[0],fn,c,p),boot_meets=(selected[1:,0]>=goal/100-1e-12).mean(),
            descriptive_winners='|'.join(np.array(POL)[tied[0]]) or 'None',boot_none_feasible=1-feasible_any[1:].mean()))
    return {'OperatingPoints':points,**{k:pd.DataFrame(t) for k,t in dict(Matched=matched,Paired=pairs,Envelope=curves,
        DecisionMap=scenarios,TrainingSelector=selector,FoldChoices=choices,Rules=fitlog).items()}}

def export11(results,out):
    out.mkdir(exist_ok=False,parents=True)
    data={k:pd.concat([d[k] for d in results],ignore_index=True) for k in results[0]}
    dm=data['DecisionMap'];pick=data['TrainingSelector']
    keys=['design','constraint','FN_cost','audio_cost_per_20s','prevalence']
    g=dm.groupby(keys)
    np.testing.assert_allclose(g.boot_best_feasible.sum()+g.boot_none_feasible.first(),1,atol=1e-8)
    np.testing.assert_allclose(g.boot_best_cost_only.sum(),1)
    data['Summary']=dm.groupby(['design','constraint','policy'],as_index=False).agg(
      scenarios=('met','size'),met_count=('met','sum'),fractional_wins=('win_share','sum'),
      mean_boot_feasible_win=('boot_best_feasible','mean'),mean_boot_meets=('boot_meets','mean'))
    data['SelectorSummary']=pick.groupby(['design','constraint'],as_index=False).agg(
      scenarios=('met','size'),met_count=('met','sum'),mean_boot_meets=('boot_meets','mean'),
      none_feasible=('descriptive_winners',lambda h:(h=='None').sum()))
    data['Pareto']=data['OperatingPoints'].query('pareto==True')
    colors=['#243b62','#805794','#ad541d','#db9d17','#6b7786','#2678b3','#00856d']
    with PdfPages(out/'CirCor_11_Figures.pdf') as pdf:
        for design in ['Grouped04','Temporal']:
            fig,axes=plt.subplots(1,2,figsize=(12,5.7))
            for policy,color in zip(POL,colors):
                a=data['Envelope'];h=a[(a.design==design)&(a.policy==policy)]
                axes[0].step(100*h.min_sens,100*h.best_spec,where='pre',color=color,label=policy,lw=1.8)
                a=data['OperatingPoints'];h=a[(a.design==design)&(a.policy==policy)]
                axes[1].scatter(h.seconds,100*h.sens,c=color,s=18,alpha=.55)
                h=h[h.pareto]
                axes[1].scatter(h.seconds,100*h.sens,edgecolors=color,s=65,facecolors='none')
            axes[0].set(xlabel='Minimum held-out sensitivity (%)',ylabel='Best observed specificity (%)',title='Descriptive envelope')
            axes[1].set(xlabel='Mean audio (seconds)',ylabel='Observed sensitivity (%)',title='Rings indicate 3-objective Pareto points')
            for ax in axes:ax.grid(alpha=.2)
            fig.suptitle(design+'   |   Held-out performance',weight='bold')
            fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4)
            fig.tight_layout(rect=(0,.11,1,.94));pdf.savefig(fig);plt.close(fig)
            for goal in (85,90,95):
                fig,axes=plt.subplots(2,4,figsize=(13,7.8))
                h=dm[(dm.design==design)&(dm.constraint==goal)]
                for ax,policy in zip(axes.flat,POL+['None feasible']):
                    col='boot_best_feasible' if policy in POL else 'boot_none_feasible'
                    z=h[h.policy==(policy if policy in POL else POL[0])].pivot_table(index='FN_cost',columns='prevalence',values=col,aggfunc='mean')
                    im=ax.imshow(z.values,origin='lower',vmin=0,vmax=1,cmap='Blues',aspect='auto')
                    ax.set(xticks=range(4),xticklabels=[5,10,20,30],yticks=range(6),yticklabels=z.index,title=policy)
                    for (i,j),v in np.ndenumerate(z.values):
                        ax.text(j,i,f'{100*v:.0f}',ha='center',va='center',color='white' if v>.55 else '#183655',fontsize=9)
                fig.subplots_adjust(left=.07,right=.91,bottom=.11,top=.86,hspace=.37,wspace=.32)
                fig.colorbar(im,cax=fig.add_axes([.93,.12,.012,.72]))
                fig.suptitle(f'{design}   |   Sensitivity floor {goal}%   |   Bootstrap win shares (%)',weight='bold')
                fig.text(.5,.915,'Equal average over six audio prices. Ties split equally. Full cost grid in DecisionMap.csv.',ha='center')
                fig.text(.5,.035,'Assumed prevalence (%)',ha='center');fig.text(.017,.5,'False negative / false positive cost',rotation=90,va='center')
                pdf.savefig(fig);plt.close(fig)
    notes="""CirCor 11 | Exploratory analysis after both campaigns were reviewed.
Frozen automatic scores from 07. Existing 08 rules fitted at integer training sensitivity targets 70-99.
No acoustic refits. The same 08 cost function tunes stage rules. Scenario optimization selects among these fitted rules, not new orders.
PositiveOnly and All4 share all decisions. Their duration differs. SelectedPair may duplicate TV_PV.
OperatingPoints reports achieved sensitivity, specificity and audio. Pareto considers all three objectives at observed prevalence.
Matched reports best observed specificity at or above each minimum held-out sensitivity. Actual sensitivity can exceed it.
Scaled pAUC is the exact mean step-envelope specificity on 80-95 or 85-95 percent sensitivity. It is not conventional ROC partial area.
No extrapolation. Missing values indicate insufficient support. Check boot_defined and defined_fraction before interpreting intervals.
Paired contrasts use common defined draws only, method minus reference. These exploratory intervals are not multiplicity adjusted.
All training choices use outer-training OOF predictions. Each fold chooses a feasible target within each policy.
TrainingSelector evaluates the actual training-chosen policy on held-out data. Exact training ties use first listed policy, tracked in FoldChoices.
DecisionMap compares held-out results for each policy at training-chosen targets. Its winners are descriptive and not a deployment rule.
Loss = prevalence * FN cost * (1-sensitivity) + (1-prevalence) * (1-specificity) + cost per 20s * reweighted audio / 20.
Audio is reweighted from class-specific means. Scenarios assume stable conditional rates and durations. Costs are hypothetical.
2000 paired participant resamples, seed 711, fixed predictions and trained choices. No refitting or uncertainty in prevalence or cost.
boot_best_feasible is frequency of minimum loss among policies meeting the floor in each draw, splitting ties.
boot_none_feasible is mass with no qualifying policy. boot_best_cost_only ignores the test floor for training-constrained candidates.
Bootstrap shares measure empirical stability, not posterior probabilities. Grid counts are not population probabilities.
Grouped04 and Temporal overlap. Time denotes recorded audio. Report violations of the training target on test."""
    result=out/'CirCor_11_Review.zip'
    with zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED) as z:
        for key,t in data.items():z.writestr(key+'.csv',t.to_csv(index=False))
        z.write(out/'CirCor_11_Figures.pdf','CirCor_11_Figures.pdf')
        z.writestr('Readme.txt',notes)
        z.writestr('Hashes.json',json.dumps(CACHE,indent=2))
    print(data['SelectorSummary'].to_string(index=False))
    print('Saved',result)
    return result

def main11(root):
    v,_,Y,D,_,_=load_data(root)
    cache=root/'07_Auto'/'Private'/'v1_1.6.1_1.16.3'
    with threadpool_limits(limits=1):
        results=[run_design(des,v,Y,D,cache) for des in ['Grouped04','Temporal']]
    return export11(results,root/'11_Decision'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))

if __name__=='__main__':
    from google.colab import drive,files
    if not Path('/content/drive/MyDrive').exists():drive.mount('/content/drive')
    report=main11(Path('/content/drive/MyDrive/Healthcare_Research_Bank/CirCor_Adaptive_Study'))
    try:files.download(str(report))
    except Exception as e:print('Use the saved Drive ZIP',e)
