# CirCor 04 v1 | CPU | one Colab cell | exploratory retrospective analysis
import sys, subprocess, importlib.util, json, hashlib, zipfile, warnings
from pathlib import Path
missing=[x for x in ['xgboost','lightgbm','catboost'] if not importlib.util.find_spec(x)]
if missing: subprocess.check_call([sys.executable,'-m','pip','install','-q',*missing])
import numpy as np, pandas as pd, sklearn, xgboost, lightgbm, catboost
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from threadpoolctl import threadpool_limits
SEED=711
S=['TV','PV','AV','MV']
MODELS=['LR','RF','XGB','LGBM','CatBoost','SVM']
FOLD_HASH='1017e4e1125f7710ec715e344b72c784209f28229eeb6bbca72cd71acbe95fad'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(ok,msg):
    if not ok: raise ValueError(msg)

def estimator(name,j,ratio):
    if name=='LR':return make_pipeline(StandardScaler(),LogisticRegression(C=[.01,.1][j],class_weight='balanced',max_iter=3000))
    if name=='SVM':return make_pipeline(StandardScaler(),SVC(C=[.5,2][j],class_weight='balanced',kernel='rbf'))
    if name=='RF':return RandomForestClassifier(n_estimators=120,min_samples_leaf=[3,10][j],class_weight='balanced',random_state=SEED,n_jobs=2)
    if name=='XGB':return xgboost.XGBClassifier(n_estimators=100,max_depth=[2,4][j],learning_rate=.05,scale_pos_weight=ratio,tree_method='hist',n_jobs=2,random_state=SEED)
    if name=='LGBM':return lightgbm.LGBMClassifier(n_estimators=100,num_leaves=[5,12][j],learning_rate=.05,class_weight='balanced',verbosity=-1,n_jobs=2,random_state=SEED)
    if name=='CatBoost':return catboost.CatBoostClassifier(iterations=100,depth=[3,5][j],learning_rate=.05,auto_class_weights='Balanced',verbose=False,allow_writing_files=False,random_seed=SEED,thread_count=2)
    raise KeyError(name)

def fit_score(name,j,X,L,tr,te):
    y=L[tr].ravel()
    m=estimator(name,j,(len(y)-y.sum())/y.sum())
    def matrix(ix):
        a=X[ix].reshape(-1,X.shape[-1])
        return pd.DataFrame(a) if name=='LGBM' else a
    m.fit(matrix(tr),y)
    if name in ('LR','SVM'): z=m.decision_function(matrix(te))
    else:
        p=np.clip(m.predict_proba(matrix(te))[:,1],1e-6,1-1e-6)
        z=np.log(p/(1-p))
    return z.reshape(-1,4)

def score_fold(X,L,Y,G,tr,te,name):
    check(not set(G[tr]) & set(G[te]),'Person overlap')
    splits=list(StratifiedGroupKFold(3,shuffle=True,random_state=SEED).split(tr,Y[tr],G[tr]))
    candidates=[]
    for j in (0,1):
        z=np.full((len(tr),4),np.nan)
        for a,b in splits:
            check(not set(G[tr[a]]) & set(G[tr[b]]),'Inner overlap')
            z[b]=fit_score(name,j,X,L,tr[a],tr[b])
        check(np.isfinite(z).all(),'Invalid inner score')
        candidates.append((average_precision_score(Y[tr],z.max(1)),z))
    j=int(np.argmax([c[0] for c in candidates]))
    ap,z=candidates[j]
    test=fit_score(name,j,X,L,tr,te)
    # Calibrate each site score against audibility, using training OOF only.
    cal=LogisticRegression(C=10,max_iter=1000).fit(z.reshape(-1,1),L[tr].ravel())
    def transform(v):return cal.predict_proba(v.reshape(-1,1))[:,1].reshape(v.shape)
    a,b=transform(z),transform(test)
    # Common referral threshold. Largest threshold retaining >=90% training OOF sensitivity.
    pos=a[Y[tr]==1]
    t=np.sort(pos.max(1))[::-1][int(np.ceil(.90*len(pos)))-1]
    # Running max is nondecreasing: a single constant low threshold can only clear at site 1.
    # Fit one low threshold for site 1 only. Ties continue.
    caught=pos[pos.max(1)>=t,0]
    tau=min(t,np.sort(caught)[int(np.floor(.025*len(pos)))])
    # Separate visit-level probability calibration for Brier, never used to select actions.
    vc=LogisticRegression(C=10,max_iter=1000).fit(z.max(1)[:,None],Y[tr])
    return dict(j=j,ap=float(ap),ap0=float(candidates[0][0]),ap1=float(candidates[1][0]),
        t=float(t),tau=float(tau),p=b.tolist(),visit=vc.predict_proba(test.max(1)[:,None])[:,1].tolist())

def actions(p,t,tau):
    hit=p>=t
    k=np.where(hit.any(1),hit.argmax(1)+1,4)
    return {'TV':(hit[:,0],np.ones(len(p),int)),
            'PV+TV':(hit[:,:2].any(1),np.full(len(p),2)),
            'All4':(hit.any(1),np.full(len(p),4)),
            'PositiveStop':(hit.any(1),k),
            'TwoSided':(hit.any(1)&(p[:,0]>=tau),np.where(p[:,0]<tau,1,k))}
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
    return v,X,L,Y,D,{p.name:sha(p) for p in paths}

def main04(root):
    v,X,L,Y,D,hashes=load_data(root)
    G=v.person.to_numpy()
    old=v.Campaign.eq('CC2014').to_numpy()
    new=v.Campaign.eq('CC2015').to_numpy() & ~np.isin(G,G[old])
    check(old.sum()==202 and Y[old].sum()==37 and new.sum()==354,'Unexpected temporal cohort')
    splits=[('Temporal',0,np.flatnonzero(old),np.flatnonzero(new))]
    for k in range(1,6):
        splits.append(('GroupedCV',k,np.flatnonzero(v.fold!=k),np.flatnonzero(v.fold==k)))
    print('Temporal train/test and positives',old.sum(),new.sum(),Y[old].sum(),Y[new].sum())
    versions={m.__name__:m.__version__ for m in [np,pd,sklearn,xgboost,lightgbm,catboost]}
    config=dict(version='04-v1',hashes=hashes,versions=versions,order=S,seed=SEED)
    ident=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
    out=root/'04_Models'/ident
    priv=out/'Private'
    priv.mkdir(exist_ok=True,parents=True)
    rows=[]; tuning=[]
    for i,(design,k,tr,te) in enumerate(splits):
        for j,name in enumerate(MODELS):
            path=priv/f'{design}_{k}_{name}.json'
            print(f'{6*i+j+1}/36',design,k,name,'cached' if path.exists() else 'training',flush=True)
            if path.exists(): res=json.loads(path.read_text())
            else:
                with threadpool_limits(limits=2):res=score_fold(X,L,Y,G,tr,te,name)
                tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps(res,allow_nan=False))
                tmp.replace(path)
            p=np.array(res['p'])
            tuning.append(dict(design=design,fold=k,model=name,train=len(tr),test=len(te),test_pos=int(Y[te].sum()),
                               **{q:res[q] for q in ['j','ap','ap0','ap1','t','tau']}))
            z=v.iloc[te][['visit','person']].copy()
            z=z.assign(design=design,outer=k,model=name,y=Y[te],prob=res['visit'],full_sec=D[te].sum(1))
            for h,s in enumerate(S):z['p_'+s]=p[:,h]
            for policy,(pred,n) in actions(p,res['t'],res['tau']).items():
                rows.append(z.assign(policy=policy,pred=pred.astype(int),sites=n,seconds=D[te].cumsum(1)[np.arange(len(te)),n-1]))
    df=pd.concat(rows,ignore_index=True)
    check(not df.duplicated(['design','model','visit','policy']).any(),'Duplicate predictions')
    df.to_csv(priv/'Predictions.csv',index=False)
    summary=[]; discrimination=[]
    for (design,m,policy),g in df.groupby(['design','model','policy']):
        y=g.y.to_numpy(); p=g.pred.to_numpy()
        tp=int(y@p); fp=int((1-y)@p); fn=int(y.sum()-tp); tn=len(y)-tp-fp-fn
        summary.append(dict(design=design,model=m,policy=policy,n=len(y),tp=tp,fp=fp,tn=tn,fn=fn,
          sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),F1=2*tp/(2*tp+fp+fn),mean_sites=g.sites.mean(),
          mean_audio_sec=g.seconds.mean(),saved_pct=100*(1-g.seconds.sum()/g.full_sec.sum())))
        if policy=='All4':
            discrimination.append(dict(design=design,model=m,AUROC=roc_auc_score(y,g.prob),
              AP=average_precision_score(y,g.prob),Brier=brier_score_loss(y,g.prob)))
    tables={'All4':pd.DataFrame(discrimination),'Policies':pd.DataFrame(summary),'Tuning':pd.DataFrame(tuning)}
    notes="""Exploratory retrospective evaluation after a pilot on both campaigns. No external validation.
Temporal fits use only complete eligible 2014 visits. 2015 excludes people in that training set.
Grouped CV is separate. Inner three-fold grouped OOF tunes two settings by visit AP, calibrates and chooses thresholds.
All4 metrics use calibrated visit probabilities. Policy decisions use calibrated site scores at one common threshold.
TV, PV+TV, and all four share this cutoff. Comparisons are not sensitivity matched.
PositiveStop refers on first hit. TwoSided also clears below tau after TV only. Order TV PV AV MV is fixed.
Training targets 90% sensitivity and <=2.5 percentage point additional loss are not test guarantees.
Audio savings exclude handling time. Do not select a winner on temporal data or train a policy on these test predictions.
"""
    report=out/'CirCor_04_Review.zip'
    with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as z:
        for name,t in tables.items():z.writestr(name+'.csv',t.to_csv(index=False))
        z.writestr('Readme.txt',notes)
        z.writestr('Config.json',json.dumps(config,indent=2))
    print(tables['All4'].round(4).to_string(index=False))
    print('Saved',report)
    return report

if __name__=='__main__':
    from google.colab import drive,files
    if not Path('/content/drive/MyDrive').exists():drive.mount('/content/drive')
    report=main04(Path('/content/drive/MyDrive/Healthcare_Research_Bank/CirCor_Adaptive_Study'))
    try:files.download(str(report))
    except Exception as e:print('Use the saved Drive ZIP',e)
