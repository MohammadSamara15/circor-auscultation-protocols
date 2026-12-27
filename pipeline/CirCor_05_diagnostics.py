# CirCor 05 | single Colab cell | CPU | exploratory diagnostic study
from pathlib import Path
import json, hashlib, zipfile
import numpy as np, pandas as pd, sklearn
from scipy.special import logit, expit
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
S=['TV','PV','AV','MV']
EXPECTED={'Private_folds.csv': '1017e4e1125f7710ec715e344b72c784209f28229eeb6bbca72cd71acbe95fad', 'features.csv': 'ac3d1b73426a2b036b54b1130bf80a1474bcb3391b97be6c96acd486f15d3a02', 'targets.csv': '77a4b112e1a1459251b53c8cd5d2f0f762389c6089767507296224e769b9e10f', 'visits.csv': '961db436be0e1a5e1b3d88681f0f8be1b23564d3386a5fe1a04d4f97c1306bd7', 'audio_index.csv': 'df4fa4f6a9b7a7969b8c1113951cef4685128c685f36b0bd1647cbceccca50db'}
PILOT={'auc': 0.9325985663082437, 'AP': 0.8700815639158237, 'all4_tp': 110, 'adaptive_tp': 106, 'adaptive_fp': 89}
PF='513451331451324522135435521521552124341235122112425412114331242353413521431225325241255415241345124123352345514135123241352325235413423512342423413511243122354343512435145152334213411251412354425312345133414541134512452134514513512332331443125244425121323452123441353234524531125251345251342513213154522453154251334121253441242351235124513213454351232435512342352434213442545112325314345123425325412345124551254542534324121354125412443511523415234153412513452345124351245531415421532453231245312435512345512413145313455244235143142345145234315124134512345135231452134251344145122453124'
PYLABEL='7cdd9b55c9def1bef7a370042a4118ddd5cf1a5066ef7e2afa0c694ba18d3c5e'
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

import os,re,tempfile,shutil,time
from scipy.io import wavfile
from scipy import signal
SEED=711
SITES=['AV','PV','TV','MV']
FULLFOLDS='5134513314521324522134521435452134522153521524345123451223412513524125341231451243551234412354123535412543512214534513215342125431423512345123451523413524135241234512435123545214512435124335123453312451234551243112345412352413523412451235145123451234512345251343125341235411243512342512345315243512435124124355123445152334512132451123425123451233541425312345132345123454511223345123452134513245412351225332331443321252444255112515132345212354411353323452453112512513452513425134252413135453224531542513341215253443512412354124353124513245132451234512435152341243551234233512435142134542123545151423245312434512314253123541234512345512543541253413254121354123541224435125341523415234125341235414234512345123435123452513134215342125341245312453124531243551234551234141523124533123455123442351423514213451452314231512345512345123445123451231452313425123454123545122341253312451'
SHA = '8c8126c36f3b566b898a4d16f78e2370790fe2eec85a0ac30f7cb2109b23616d'
SENS_TARGET = 0.90      # threshold t gives this sensitivity for the all-four-site protocol (training folds)
MAX_LOSS = 0.025        # allowed sensitivity loss versus all four sites (training folds)
BANDS = [25, 50, 100, 150, 200, 300, 400, 600, 800]
STATES = {1: 'S1', 2: 'sys', 3: 'S2', 4: 'dia'}


def sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def extract(zip_path, dest):
    dest = Path(dest)
    mark = dest / 'EXTRACTED_OK'
    if mark.exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            if m.is_dir() or '..' in m.filename or m.filename.startswith('/'):
                continue
            if not re.search(r'(training_data\.csv|\.wav|\.tsv|\.txt)$', m.filename):
                continue
            z.extract(m, dest)
    mark.write_text('ok')
    return dest


def first_takes(txt):
    """Location -> first listed recording stem, from the patient's header file."""
    out = {}
    for line in Path(txt).read_text().splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 3 and parts[0] in SITES + ['Phc'] and parts[2].endswith('.wav'):
            out.setdefault(parts[0], parts[2][:-4])
    return out


def features(wav, tsv):
    fs, x = wavfile.read(wav)
    x = x.astype(float)
    dur = len(x) / fs
    x = x - x.mean()
    if x.std() == 0:
        return None, dur
    b, a = signal.butter(4, [25, 800], btype='band', fs=fs)
    x = signal.filtfilt(b, a, x) / (x.std() + 1e-12)
    f, t, Z = signal.stft(x, fs=fs, nperseg=128, noverlap=96, boundary=None)
    P = np.abs(Z) ** 2 + 1e-12
    band = np.stack([P[(f >= lo) & (f < hi)].mean(0) for lo, hi in zip(BANDS[:-1], BANDS[1:])])   # 8 x frames
    logb = np.log(band)
    seg = pd.read_csv(tsv, sep='\t', header=None, names=['start', 'end', 'state']) if os.path.exists(tsv) else pd.DataFrame(columns=['start', 'end', 'state'])
    state = np.zeros(len(t), int)
    for r in seg.itertuples():
        state[(t >= r.start) & (t < r.end)] = int(r.state)
    feat = {'dur_s': dur, 'annot_frac': float((state > 0).mean())}
    ref = logb[:, (state == 1) | (state == 3)].mean(1) if ((state == 1) | (state == 3)).any() else np.full(8, np.nan)
    for k, nm in STATES.items():
        m = state == k
        v = logb[:, m].mean(1) if m.any() else np.full(8, np.nan)
        for j in range(8):
            feat[f'{nm}_b{j}'] = v[j] - (ref[j] if nm in ('sys', 'dia') else logb[j].mean())
    # spectral flatness of systole and diastole (100 to 800 Hz)
    sel = (f >= 100) & (f < 800)
    for k, nm in ((2, 'sys'), (4, 'dia')):
        m = state == k
        if m.any():
            S = P[sel][:, m]
            feat[f'{nm}_flat'] = float(np.mean(np.exp(np.log(S).mean(0)) / S.mean(0)))
        else:
            feat[f'{nm}_flat'] = np.nan
    # beat-level consistency of systolic excess energy (100 to 400 Hz)
    mid = (f >= 100) & (f < 400)
    e = np.log(P[mid].mean(0))
    s1 = seg[seg.state == 1]; sy = seg[seg.state == 2]
    ratios = []
    for r in sy.itertuples():
        prev = s1[s1.end <= r.start + 1e-6].tail(1)
        if prev.empty:
            continue
        ms = (t >= r.start) & (t < r.end); m1 = (t >= prev.start.iloc[0]) & (t < prev.end.iloc[0])
        if ms.any() and m1.any():
            ratios.append(e[ms].mean() - e[m1].mean())
    ratios = np.array(ratios)
    feat['sysx_med'] = float(np.median(ratios)) if len(ratios) else np.nan
    feat['sysx_iqr'] = float(np.subtract(*np.percentile(ratios, [75, 25]))) if len(ratios) > 3 else np.nan
    feat['sysx_p90'] = float(np.percentile(ratios, 90)) if len(ratios) > 3 else np.nan
    feat['n_beats'] = int(len(s1))
    feat['hr_bpm'] = 60 * len(s1) / dur if dur > 0 else np.nan
    for k, nm in ((2, 'sys'), (4, 'dia')):
        d = (seg[seg.state == k].end - seg[seg.state == k].start)
        feat[f'{nm}_dur'] = float(d.mean()) if len(d) else np.nan
    return feat, dur


def visit_table(root):
    csv = next(Path(root).rglob('training_data.csv'))
    data_dir = csv.parent / 'training_data'
    d = pd.read_csv(csv)
    d.columns = [c.strip() for c in d.columns]
    d['pid'] = d['Patient ID'].astype(int)
    add = pd.to_numeric(d.get('Additional ID'), errors='coerce')
    d['person'] = np.where(add.notna(), np.minimum(d.pid, add.fillna(1e12)).astype(int), d.pid)
    d['locs'] = d['Recording locations:'].astype(str).str.split('+') if 'Recording locations:' in d else d['Recording locations'].astype(str).str.split('+')
    d['mlocs'] = d['Murmur locations'].fillna('').astype(str).apply(lambda s: [x for x in s.split('+') if x])
    d['complete'] = d.locs.apply(lambda L: all(s in L for s in SITES))
    return d, data_dir


def build_table(root):
    t0=time.time()
    d,data_dir=visit_table(root)
    known=d[d.Murmur.isin(['Present','Absent'])].copy()
    rows = []
    for i,v in enumerate(known.itertuples()):
        if i%100==0: print("Extracting",i,"/",len(known),flush=True)
        takes = first_takes(data_dir / f'{v.pid}.txt')
        for s in SITES:
            if s not in takes:
                continue
            stem = takes[s]
            ft, dur = features(data_dir / f'{stem}.wav', data_dir / f'{stem}.tsv')
            if ft is None:
                continue
            y = int(v.Murmur == 'Present' and s in v.mlocs)
            rows.append({'pid': v.pid, 'person': v.person, 'site': s, 'y_site': y, 'y_visit': int(v.Murmur == 'Present'),
                         'complete': v.complete, 'seconds': dur, **ft})
    R = pd.DataFrame(rows)
    for s in SITES:
        R[f'site_{s}'] = (R.site == s).astype(int)
    feat_cols = [c for c in R.columns if c not in ('pid', 'person', 'site', 'y_site', 'y_visit', 'complete', 'seconds')]
    print('Site recordings', len(R), '| site positives', int(R.y_site.sum()), '| features', len(feat_cols), f'| {time.time() - t0:.0f} s')


    R['fold']=R.pid.map(dict(zip(sorted(R.pid.unique()),map(int,FULLFOLDS))))
    return R

def hist():
    return HistGradientBoostingClassifier(max_iter=300,learning_rate=.05,max_leaf_nodes=15,
        l2_regularization=1.0,min_samples_leaf=20,class_weight='balanced',random_state=711)
def pilot(root,v,L,D):
    cache=root/'05_Diagnostics'/'Private'/'pilot_v1.csv.gz'
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory() as work:
            local=Path(work)/'raw.zip'
            shutil.copyfile(root.parent/'01_Raw/CirCor_1.0.3.zip',local)
            check(sha256(local)==SHA,'Unexpected raw file')
            R=build_table(extract(local,Path(work)/'raw'))
            tmp=cache.with_suffix('.tmp')
            R.to_csv(tmp,index=False,compression='gzip')
            tmp.replace(cache)
    R=pd.read_csv(cache,float_precision='round_trip')
    check(len(R)==2982 and R.pid.nunique()==len(FULLFOLDS) and R.groupby('person').fold.nunique().max()==1,'Archive mismatch')
    cols=list(R.loc[:,'dur_s':'site_MV'].columns)
    check(len(cols)==47,'Expected 43 + 4 inputs')
    R['score']=np.nan
    for k in range(1,6):
        tr=R.fold!=k
        h=hist().fit(R.loc[tr,cols],R.loc[tr,'y_site'])
        R.loc[~tr,'score']=h.predict_proba(R.loc[~tr,cols])[:,1]
    C=R[R.complete].set_index(['pid','site']).loc[pd.MultiIndex.from_product([v.visit,S])]
    check(np.array_equal(C.y_site.values.reshape(-1,4),L),'Site target mismatch')
    check(np.array_equal(C.fold.values[::4],list(map(int,PF))),'Fold mismatch')
    P=C.score.values.reshape(-1,4).max(1)
    y=C.y_visit.values[::4]
    same=np.allclose(D,C.seconds.values.reshape(-1,4))
    replay=dict(auc=roc_auc_score(y,P),AP=average_precision_score(y,P),same_durations=bool(same),
                missing_segment_rows=int(C.annot_frac.eq(0).sum()))
    print('Pilot refit',replay,flush=True)
    check(same,'Different first takes. Inspect visit headers before comparison.')
    return C[cols].to_numpy(float).reshape(-1,4,len(cols)),cols,replay

def fit(X,L,tr,te,model):
    x=X[tr].reshape(len(tr)*4,-1)
    y=L[tr].ravel()
    u=X[te].reshape(len(te)*4,-1)
    if model=='SVM':
        clf=make_pipeline(StandardScaler(),SVC(C=.5,class_weight='balanced'))
    else:
        clf=hist()
    clf.fit(x,y)
    return clf.decision_function(u).reshape(-1,4)

def summarize(g):
    y=g.y.to_numpy()
    q=g.prob.to_numpy()
    z=logit(np.clip(q,1e-6,1-1e-6))
    c=LogisticRegression(C=1e5,max_iter=1000).fit(z[:,None],y)
    return dict(n=len(y),positive=int(y.sum()),AUROC=roc_auc_score(y,q),
        AP=average_precision_score(y,q),Brier=brier_score_loss(y,q),
        prevalence=y.mean(),mean_probability=q.mean(),cal_intercept=c.intercept_[0],
        cal_slope=c.coef_[0,0],negative_median=np.median(q[y==0]),positive_median=np.median(q[y==1]))

def analyze(v,X,L,Y,D,cols,H,names,replay,cache=None):
    G=v.person.to_numpy()
    old=v.Campaign.eq('CC2014').to_numpy()
    new=v.Campaign.eq('CC2015').to_numpy() & ~np.isin(G,G[old])
    check((old.sum(),Y[old].sum(),new.sum(),Y[new].sum())==(202,37,354,70),'Temporal mismatch')
    check(hashlib.sha256(''.join(map(str,Y)).encode()).hexdigest()==PYLABEL,'Pilot cohort mismatch')
    pf=np.array(list(PF),int)
    jobs=[('Temporal',0,np.flatnonzero(old),np.flatnonzero(new))]
    for design,folds in [('Grouped04',v.fold.to_numpy()),('PilotFolds',pf)]:
        for k in range(1,6):
            jobs.append((design,k,np.flatnonzero(folds!=k),np.flatnonzero(folds==k)))
    drift=[]
    for h,site in enumerate(S):
        for j,c in enumerate(cols):
            a,b=X[old,h,j],X[new,h,j]
            drift.append(dict(site=site,feature=c,mean14=a.mean(),mean15=b.mean(),
                SMD=(b.mean()-a.mean())/max(1e-12,np.sqrt((a.var()+b.var())/2)),
                KS=ks_2samp(a,b,method='asymp').statistic))
    rows=[]; rules=[]; calibr=[]; raw=[]
    for design,k,tr,te in jobs:
        check(not set(G[tr]) & set(G[te]),'Participant overlap')
        inner=list(StratifiedGroupKFold(3,shuffle=True,random_state=711).split(tr,Y[tr],G[tr]))
        for model,mask in [('Phase43',None),('Phase34',None),('HGB59',np.ones(X.shape[2],bool)),('SVM',np.ones(X.shape[2],bool)),
                           ('HGB_noQC',np.array([not c.startswith('qc_') for c in cols]+[True]*4))]:
            print(design,k,model,flush=True)
            if model=='Phase43': Z=H
            elif model=='Phase34': Z=H[:,:,[i for i,c in enumerate(names) if c.startswith(('S1_','S2_','sys_b','dia_b','site_')) or c.endswith('_flat')]]
            else: Z=X[:,:,mask]
            file=cache/f'{design}_{k}_{model}.npz' if cache else None
            if file and file.exists():
                with np.load(file) as cached: z,test=cached['z'],cached['test']
            else:
                z=np.full((len(tr),4),np.nan)
                for a,b in inner:
                    check(not set(G[tr[a]]) & set(G[tr[b]]),'Inner overlap')
                    z[b]=fit(Z,L,tr[a],tr[b],model)
                check(np.isfinite(z).all(),'Missing inner predictions')
                test=fit(Z,L,tr,te,model)
                if file:
                    tmp=file.with_suffix('.tmp')
                    with tmp.open('wb') as handle:np.savez(handle,z=z,test=test)
                    tmp.replace(file)
            raw.append(pd.DataFrame(dict(design=design,model=model,y=Y[te],prob=expit(test.max(1)))))
            sitecal=LogisticRegression(C=10).fit(z.reshape(-1,1),L[tr].ravel())
            def siteprob(x):return sitecal.predict_proba(x.reshape(-1,1))[:,1].reshape(x.shape)
            A,B=siteprob(z),siteprob(test)
            for agg in ['Max','Mean','Top2','TV','TV_PV']:
                def combine(p):
                    if agg=='Max':return p.max(1)
                    if agg=='Mean':return p.mean(1)
                    if agg=='Top2':return np.sort(p,axis=1)[:,-2:].mean(1)
                    if agg=='TV':return p[:,0]
                    return p[:,:2].max(1)
                def scale(p):return logit(np.clip(combine(p),1e-7,1-1e-7))[:,None]
                cal=LogisticRegression(C=10).fit(scale(A),Y[tr])
                qa=cal.predict_proba(scale(A))[:,1]
                qb=cal.predict_proba(scale(B))[:,1]
                tag=dict(design=design,model=model,aggregation=agg)
                if design=='Temporal':
                    for sample,yy,qq in [('2014_inner_fit',Y[tr],qa),('2015_test',Y[te],qb)]:
                        calibr.append(dict(**tag,sample=sample,**summarize(pd.DataFrame(dict(y=yy,prob=qq)))))
                frame=pd.DataFrame(dict(**tag,fold=k,visit=v.visit.values[te],person=G[te],y=Y[te],prob=qb))
                rows.append(frame)
                for goal in [80,85,90,95]:
                    pos=qa[Y[tr]==1]
                    cutoff=np.sort(pos)[::-1][(goal*len(pos)+99)//100-1]
                    pred=qb>=cutoff
                    n=np.full(len(te),{'TV':1,'TV_PV':2}.get(agg,4))
                    policies=[('Fixed',pred,n)]
                    tau=np.nan
                    if agg=='Max' and cal.coef_[0,0]>0:
                        def running(P):
                            x=logit(np.clip(P,1e-7,1-1e-7))
                            return expit(x*cal.coef_[0,0]+cal.intercept_[0])
                        aa,bb=running(A),running(B)
                        hit=bb>=cutoff
                        # Compare on the exact same floating-point scale.
                        hit[:,-1]|=pred
                        hit[~pred]=False
                        steps=np.where(pred,hit.argmax(1)+1,4)
                        detected=aa[(Y[tr]==1)&(qa>=cutoff),0]
                        tau=min(cutoff,np.sort(detected)[int(.025*len(pos))])
                        clear=bb[:,0]<tau
                        policies.extend([('PositiveStop',pred,steps),('TwoSided',pred & ~clear,np.where(clear,1,steps))])
                    for policy,decision,steps in policies:
                        rules.append(frame.assign(target=goal,policy=policy,threshold=cutoff,
                            tau=tau if policy=='TwoSided' else np.nan,pred=decision.astype(int),sites=steps,
                            audio=D[te].cumsum(1)[np.arange(len(te)),steps-1],full=D[te].sum(1)))
    scores=pd.concat(rows,ignore_index=True)
    dec=pd.concat(rules,ignore_index=True)
    keys=['design','model','aggregation']
    check(not scores.duplicated(keys+['visit']).any(),'Duplicate test rows')
    metrics=[dict(zip(keys,key),**summarize(g)) for key,g in scores.groupby(keys)]
    keys+=['target','policy']
    summary=[]
    for key,g in dec.groupby(keys):
        y,p=g.y.to_numpy(),g.pred.to_numpy()
        tp=int(y@p);fp=int((1-y)@p);fn=int(y.sum()-tp);tn=len(g)-tp-fp-fn
        summary.append(dict(zip(keys,key),n=len(g),tp=tp,fp=fp,fn=fn,tn=tn,
           sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),referral_pct=100*p.mean(),
           mean_sites=g.sites.mean(),audio_saved_pct=100*(1-g.audio.sum()/g.full.sum())))
    tables={'Metrics':pd.DataFrame(metrics),'Policies':pd.DataFrame(summary),
        'TemporalCalibration':pd.DataFrame(calibr),'Shift':pd.DataFrame(drift).sort_values('KS',ascending=False),
        'Thresholds':dec[keys+['fold','threshold','tau']].drop_duplicates(),
        'PilotReplay':pd.DataFrame([dict(source="archive",**PILOT),dict(source="refit",**replay)])}
    tables['RawDiscrimination']=pd.DataFrame([dict(design=a,model=b,AUROC=roc_auc_score(g.y,g.prob),AP=average_precision_score(g.y,g.prob)) for (a,b),g in pd.concat(raw).groupby(['design','model'])])
    return tables,dec

def run05(root):
    inputs=load_data(root)
    with threadpool_limits(limits=2):
        phase=pilot(root,inputs[0],inputs[2],inputs[4])
        cache=root/'05_Diagnostics'/'Private'/('fits_v1_'+sklearn.__version__)
        cache.mkdir(parents=True,exist_ok=True)
        tables,dec=analyze(*inputs,*phase,cache=cache)
    from datetime import datetime,timezone
    out=root/'05_Diagnostics'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    (out/'Private').mkdir(parents=True)
    dec.to_csv(out/'Private'/'Decisions.csv.gz',index=False)
    notes="""Exploratory after inspection of 2015 outcomes. No independent confirmation.
PilotReplay contains existing metrics recomputed from archived pilot probabilities before packaging.
PilotFolds uses the archived fold sequence aligned by sorted visit ID on the same 585 complete visits.
Refit uses original pilot extractor, HGB settings, archived folds and incomplete training visits. Refit evaluates AUROC and AP only.
Phase43 uses all original features. Phase34 uses phase spectral contrasts and flatness only. Both require provided TSV segmentations.
All HGB variants use identical pilot settings on complete visits in controlled comparisons. Compare the refit with PilotFolds Phase43
with caution because calibration and training cohort differ. Archived thresholds were not strictly nested.
Missing phase features are handled by HGB. Phase-based results are annotation-assisted, not autonomous audio screening.
HGB59 and HGB_noQC differ only by QC features. SVM C=0.5 is fixed, unlike tuned stage 04.
Site one-hot included. Training-only three-fold grouped predictions fit sigmoid site and visit calibrators and cutoffs.
2014_inner_fit describes the calibration fit itself, so its apparent performance can be optimistic.
Max/Mean/Top2 use four sites. TV_PV is their two-site maximum. Each aggregation has its own training cutoff.
Targets are training sensitivities in percent. Compare achieved sensitivity, specificity and referrals, not targets alone.
Only Max permits first-hit stopping here. TwoSided also allows early clearance after TV only.
Order TV PV AV MV. Savings are recording durations only. Shift statistics are descriptive.
"""
    report=out/'CirCor_05_Review.zip'
    with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as z:
        for name,t in tables.items():z.writestr(name+'.csv',t.to_csv(index=False))
        z.writestr('Readme.txt',notes)
        z.writestr('Config.json',json.dumps(dict(inputs=EXPECTED,sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__),indent=2))
    print(tables['Metrics'].query("aggregation=='Max'").round(4).to_string(index=False))
    print('Saved',report)
    return report
if __name__=='__main__':
    from google.colab import drive,files
    if not Path('/content/drive/MyDrive').exists():drive.mount('/content/drive')
    report=run05(Path('/content/drive/MyDrive/Healthcare_Research_Bank/CirCor_Adaptive_Study'))
    try:files.download(str(report))
    except Exception as e:print('Use saved Drive ZIP',e)
