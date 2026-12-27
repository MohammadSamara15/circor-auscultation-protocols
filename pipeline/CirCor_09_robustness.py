# CirCor 09 | exploratory robustness checks | Colab CPU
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

CACHE={'Temporal_0_Phase34.npz': '23ee1fafe44d836c74f1435eaae0716818f638cf7fe440d0a91b143b9160b335', 'Grouped04_1_Phase34.npz': '222cae404e72a688121847ab150aba8deab23eefd944590f2d077c626e8ffe0c', 'Grouped04_2_Phase34.npz': '70426f9a6e3535c54deaf9cc18a47bb8c58c243a0424487a03283aeff7848449', 'Grouped04_3_Phase34.npz': '4c237370f8bd8ccbca47956656ceba56a29faa963050014d08562b8eacdd8885', 'Grouped04_4_Phase34.npz': '7123af62160b27713881d9cf80053efa4f843c9545db9ddd041aa27edfe413a6', 'Grouped04_5_Phase34.npz': '5da806c014cdfe468f56782129de17c475d5fcac409026519f245be2be39b97a'}
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.special import expit
from datetime import datetime,timezone
from threadpoolctl import threadpool_limits
POL=['All4','TV_PV','SelectedPair','PositiveOnly','FixedStage','AdaptiveStage']
PAIRS=[('AdaptiveStage','FixedStage'),('TV_PV','AdaptiveStage'),('AdaptiveStage','All4')]
def rate(a,b):return a/b if b else np.nan
def counts(g):
    y=g.y.to_numpy(int); p=g.pred.to_numpy(int)
    tp=int(y@p);fp=int((1-y)@p);pos=int(y.sum());neg=len(y)-pos
    return dict(n=len(g),people=g.person.nunique(),positive=pos,negative=neg,TP=tp,FN=pos-tp,FP=fp,TN=neg-fp,
       sensitivity=rate(tp,pos),specificity=rate(neg-fp,neg),PPV=rate(tp,tp+fp),NPV=rate(neg-fp,neg+pos-tp-fp),
       referral=p.mean(),seconds=g.audio.mean(),sites=g.sites.mean(),saved_pct=100*(1-g.audio.sum()/g.full.sum()))

def calibration(v,Y,cache):
    scores=[];summary=[];bins=[]
    old=v.Campaign.eq('CC2014').to_numpy()
    new=v.Campaign.eq('CC2015').to_numpy() & ~v.person.isin(v.person[old]).to_numpy()
    jobs=[('Temporal',0,old,new)]+[('Grouped04',i,v.fold.to_numpy()!=i,v.fold.to_numpy()==i) for i in range(1,6)]
    for design,k,tr,te in jobs:
        file=cache/f'{design}_{k}_Phase34.npz'
        check(sha(file)==CACHE[file.name],'Unexpected cache '+file.name)
        with np.load(file,allow_pickle=False) as q:
            a=q['z'].max(1); b=q['test'].max(1)
        check(len(a)==tr.sum() and len(b)==te.sum(),'Cache shape')
        model=LogisticRegression(C=10,max_iter=1000).fit(a[:,None],Y[tr])
        logit=model.decision_function(b[:,None])
        scores.append(pd.DataFrame(dict(design=design,fold=k,visit=v.visit.values[te],y=Y[te],margin=b,logit=logit,prob=expit(logit))))
    scores=pd.concat(scores,ignore_index=True)
    for design,g in scores.groupby('design'):
        y=g.y.to_numpy(); p=g.prob.to_numpy()
        m=LogisticRegression(C=1e6,max_iter=1000).fit(g[['logit']],y)
        ece=0
        for i,h in g.groupby(np.minimum((10*p).astype(int),9)):
            err=h.prob.mean()-h.y.mean();ece+=len(h)*abs(err)/len(g)
            bins.append(dict(design=design,lower=i/10,upper=(i+1)/10,n=len(h),predicted=h.prob.mean(),observed=h.y.mean()))
        summary.append(dict(design=design,n=len(g),observed=y.mean(),predicted=p.mean(),Brier=np.mean((y-p)**2),
            ECE10=ece,intercept=m.intercept_[0],slope=m.coef_[0,0],raw_AUROC=roc_auc_score(y,g.margin),
            calibrated_AUROC=roc_auc_score(y,p),AP=average_precision_score(y,p)))
    return scores,pd.DataFrame(summary),pd.DataFrame(bins)

def exact_flip(x):
    # Distribution under within-person exchangeability, including repeated visits.
    a=np.asarray(x,int);s=abs(a.sum());weights=np.abs(a[a!=0])
    if s==0:return 1.
    prob=np.array([1.])
    for w in weights:
        prob=(np.pad(prob,(0,w))+np.pad(prob,(w,0)))*.5
    return min(1.,prob[np.abs(2*np.arange(len(prob))-weights.sum())>=s].sum())
def holm(df):
    p=df.p_raw.to_numpy();idx=p.argsort()
    adj=np.empty(len(p));adj[idx]=np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)))
    df['p_Holm']=adj
    return df

def analyze09(d,visits):
    tables={};sub=[];cost=[];duration=[];error=[];tests=[];first=[];selection=[];pairs=[];bounds=[]
    for var in ['Overall','Age','Sex','Campaign','Outcome']:
        u=visits.assign(Overall='All') if var=='Overall' else visits
        for (complete,level),g in u.groupby(['four',var],dropna=False):
            p=g.Murmur.eq('Present').sum();unknown=g.Murmur.eq('Unknown').sum()
            selection.append(dict(variable=var,level=level,complete=complete,n=len(g),people=g.person.nunique(),
                  positive=p,unknown=unknown,unknown_pct=100*unknown/len(g),prevalence_known=rate(p,len(g)-unknown)))
    base=d[d.target==90].copy()
    for design,block in base.groupby('design'):
        gs={p:g.sort_values('visit').reset_index(drop=True) for p,g in block.groupby('policy')}
        a=gs['All4'];y=a.y.values
        check(all(np.array_equal(g.visit,a.visit) for g in gs.values()),'Unpaired visits')
        ids=pd.factorize(a.person)[0];n=ids.max()+1
        W=np.random.default_rng(711).multinomial(n,np.ones(n)/n,size=2000).astype(float)
        def resample(x):return W@np.bincount(ids,weights=np.asarray(x,float))
        def interval(x,den):
            v=resample(den);ok=v>0
            return np.percentile(resample(x)[ok]/v[ok],[2.5,97.5])
        for policy,g in gs.items():
            tag=dict(design=design,policy=policy)
            for var in ['Age','Sex','Campaign']:
                for lev,h in g.groupby(var,dropna=False):
                    ss=counts(h)
                    sub.append(dict(**tag,variable=var,level=lev,**ss,small_pos=ss['positive']<10,small_neg=ss['negative']<10))
            for val in [0,1]:
                for pred in [0,1]:
                    h=g[(g.y==val)&(g.pred==pred)]
                    error.append(dict(**tag,truth=val,predicted=pred,n=len(h),mean_sites=h.sites.mean(),mean_audio=h.audio.mean(),
                      median_available_audio=h.full.median(),median_all4_probability=h.prob.median()))
            for choice,h in [('All',g),('OnePerPerson',g.sort_values(['Campaign','visit']).drop_duplicates('person'))]:
                first.append(dict(**tag,sample=choice,**counts(h)))
            m=counts(g)
            for fn in [1,2,5,10,20,50,100]:
                for unit in [0,.01,.02,.05,.10,.25]:
                    cost.append(dict(**tag,FN_cost=fn,audio_cost_per_20s=unit,
                      mean_loss=(m['FP']+fn*m['FN'])/len(g)+unit*m['seconds']/20))
            for fixed in [0,10,20,30]:
                for overhead in [0,5,10,20]:
                    observed=g.audio if fixed==0 else fixed*g.sites
                    full=g.full if fixed==0 else 4*fixed+0*g.full
                    used=observed+overhead*(g.sites-1); full=full+3*overhead
                    duration.append(dict(**tag,seconds_per_site=fixed or 'observed',move_sec=overhead,
                        mean_seconds=used.mean(),saving_seconds=(full-used).mean(),saving_pct=100*(1-used.sum()/full.sum())))
            p=g.pred.values
            b=dict(**tag,**m)
            for key,num,den in [('sens',p*y,y),('spec',(1-p)*(1-y),1-y),('saving_pct',100*(g.full-g.audio),g.full)]:
                b[key+'_lo'],b[key+'_hi']=interval(num,den)
            bounds.append(b)
        for x,ref in PAIRS:
            g,h=gs[x],gs[ref];delta=g.pred.values-h.pred.values
            for metric,den,sign in [('sensitivity',y,1),('specificity',1-y,-1)]:
                u=sign*delta*den
                clustered=np.bincount(ids,weights=u).astype(int)
                lo,hi=interval(100*u,den)
                tests.append(dict(design=design,method=x,reference=ref,metric=metric,difference_pp=100*u.sum()/den.sum(),
                    lower=lo,upper=hi,better_visits=int((u>0).sum()),worse_visits=int((u<0).sum()),
                    nonzero_people=np.count_nonzero(clustered),p_raw=exact_flip(clustered)))
            for metric,arr in [('seconds',g.audio-h.audio),('scenario_cost',g.cost-h.cost)]:
                lo,hi=interval(arr,np.ones(len(arr)))
                pairs.append(dict(design=design,method=x,reference=ref,metric=metric,difference=arr.mean(),lower=lo,upper=hi))
    costs=pd.DataFrame(cost)
    costs['excess_vs_min']=costs.mean_loss-costs.groupby(['design','FN_cost','audio_cost_per_20s']).mean_loss.transform('min')
    for k,t in dict(Performance=bounds,Subgroups=sub,ErrorProfile=error,OnePerPerson=first,Eligibility=selection,
                    Duration=duration,PairedTimeCost=pairs).items():tables[k]=pd.DataFrame(t)
    tables['CostScenarios']=costs
    tables['PairedHolm']=holm(pd.DataFrame(tests))
    tables['AcrossTargets']=pd.DataFrame([dict(design=k[0],target=k[1],policy=k[2],**counts(h))
        for k,h in d.groupby(['design','target','policy'])])
    return tables

def main09(root):
    v,_,Y,_,visits,_=load_data(root)
    cache=root/'07_Auto'/'Private'/'v1_1.6.1_1.16.3'
    candidates=sorted((root/'08_Sensitivity').glob('*/CirCor_08_Review.zip'),reverse=True)
    for report in candidates:
        path=report.parent/'Private'/'Decisions.csv.gz'
        if not path.exists():continue
        with zipfile.ZipFile(report) as z:
            if json.loads(z.read('Cache.json'))!=CACHE:continue
            ref=pd.read_csv(z.open('Main.csv'))
        break
    else:raise FileNotFoundError('Cannot locate matched 08 report and Private/Decisions.csv.gz')
    print('Verified source',report)
    d=pd.read_csv(path)
    d=d[d.policy.isin(POL)].copy()
    keys=['design','target','policy','visit']
    check(len(d)==(585+354)*4*6 and not d.duplicated(keys).any(),'Missing or duplicate rows')
    scores,cal,bins=calibration(v,Y,cache)
    d=d.merge(scores,on=['design','fold','visit','y'],how='left',validate='m:1')
    check(d.prob.notna().all(),'Score alignment error')
    d=d.merge(visits[['visit','person','Age','Sex','Campaign','Murmur']],on=['visit','person'],how='left',validate='m:1')
    check(d.Murmur.notna().all() and (d.y==d.Murmur.eq('Present')).all(),'Visit alignment error')
    for k,g in d.groupby(keys[:3]):
        h=ref[(ref.design==k[0])&(ref.target==k[1])&(ref.policy==k[2])].iloc[0]
        m=counts(g)
        check(all(np.isclose(m[c],h[c]) for c in ['n','TP','FN','FP','TN','seconds','saved_pct']),'08 mismatch '+str(k))
    print('All 48 comparisons verified')
    with threadpool_limits(limits=1):tables=analyze09(d,visits)
    tables.update(Calibration=cal,Reliability=bins)
    out=root/'09_Robustness'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    (out/'Private').mkdir(parents=True)
    scores.to_csv(out/'Private'/'All4_calibration.csv',index=False)
    e=d[(d.target==90)&(d.y!=d.pred)]
    e.to_csv(out/'Private'/'Errors.csv.gz',index=False)
    notes="""Exploratory secondary analysis of frozen CirCor 08 decisions. No model selection or external confirmation.
Target 90 is descriptive. Other targets summarized separately. Report actual sensitivity. No noninferiority margin.
PairedHolm: two-sided exact sign flips of net correct classification differences within person under exchangeability.
One Holm family of 12 comparisons (3 contrasts x 2 metrics x 2 designs). Secondary analyses descriptive.
95% percentile intervals: 2000 paired person resamples conditional on predictions, no retraining. Degenerate intervals do not prove equivalence.
Calibration: visit-level All4 max margin logistic mapping fitted separately on training OOF scores. Not policy confidence.
Intercept and slope jointly estimated on evaluation data as diagnostics only. ECE uses ten equal-width bins.
Cost scenarios rescore frozen strategies, FP cost 1. No currency. Duration scenarios change accounting only, not input waveforms or predictions.
OnePerPerson keeps earliest campaign, visit ID tie break, among eligible evaluation visits. Eligibility uses all audit visits.
Subgroup rates with <10 positives or negatives are unstable. Blank values mean undefined. No patient identifiers in this ZIP."""
    result=out/'CirCor_09_Review.zip'
    with zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED) as z:
        for k,t in tables.items():z.writestr(k+'.csv',t.to_csv(index=False))
        z.writestr('Readme.txt',notes)
        z.writestr('Checks.json',json.dumps(dict(step08=sha(report),decisions=sha(path),cache=CACHE),indent=2))
    print(cal.round(4).to_string(index=False))
    print(tables['PairedHolm'].round(4).to_string(index=False))
    print('Saved',result)
    return result
if __name__=='__main__':
    from google.colab import drive,files
    if not Path('/content/drive/MyDrive').exists():drive.mount('/content/drive')
    report=main09(Path('/content/drive/MyDrive/Healthcare_Research_Bank/CirCor_Adaptive_Study'))
    try:files.download(str(report))
    except Exception as e:print('Use saved Drive ZIP',e)
