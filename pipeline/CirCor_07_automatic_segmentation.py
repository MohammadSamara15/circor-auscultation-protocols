# CirCor 07 | automatic segmentation | Colab CPU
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

import io,tempfile,shutil,scipy,sklearn
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from scipy.io import wavfile
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits
SEED=711
BANDS = [25, 50, 100, 150, 200, 300, 400, 600, 800]
STATES = {1: 'S1', 2: 'sys', 3: 'S2', 4: 'dia'}
SHA = '8c8126c36f3b566b898a4d16f78e2370790fe2eec85a0ac30f7cb2109b23616d'
def hist():
    return HistGradientBoostingClassifier(max_iter=300,learning_rate=.05,max_leaf_nodes=15,
        l2_regularization=1.0,min_samples_leaf=20,class_weight='balanced',random_state=711)
def spectrum(blob):
    fs, x = wavfile.read(io.BytesIO(blob))
    x = x.astype(float)
    check(fs==4000 and x.ndim==1,"Unexpected WAV")
    x = x - x.mean()
    if x.std() == 0:
        raise ValueError("Silent WAV")
    b, a = signal.butter(4, [25, 800], btype='band', fs=fs)
    x = signal.filtfilt(b, a, x) / (x.std() + 1e-12)
    f, t, Z = signal.stft(x, fs=fs, nperseg=128, noverlap=96, boundary=None)
    P = np.abs(Z) ** 2 + 1e-12
    band = np.stack([P[(f >= lo) & (f < hi)].mean(0) for lo, hi in zip(BANDS[:-1], BANDS[1:])])   # 8 x frames
    logb = np.log(band)
    return t,logb,P[(f>=100)&(f<800)]
def phase34(logb,band,state):
    feat={}
    ref = logb[:, (state == 1) | (state == 3)].mean(1) if ((state == 1) | (state == 3)).any() else np.full(8, np.nan)
    for k, nm in STATES.items():
        m = state == k
        v = logb[:, m].mean(1) if m.any() else np.full(8, np.nan)
        for j in range(8):
            feat[f'{nm}_b{j}'] = v[j] - (ref[j] if nm in ('sys', 'dia') else logb[j].mean())
    # spectral flatness of systole and diastole (100 to 800 Hz)

    for k, nm in ((2, 'sys'), (4, 'dia')):
        m = state == k
        if m.any():
            S = band[:,m]
            feat[f'{nm}_flat'] = float(np.mean(np.exp(np.log(S).mean(0)) / S.mean(0)))
        else:
            feat[f'{nm}_flat'] = np.nan
    return np.array(list(feat.values()))
def annotations(z,path,t):
    key=path[:-4]+'.tsv'
    state=np.zeros(len(t),int)
    if key in z.NameToInfo:
        for line in z.read(key).decode('utf-8-sig').splitlines():
            if not line.strip():continue
            a,b,c=map(float,line.split()[:3])
            state[np.searchsorted(t,a):np.searchsorted(t,b)]=int(c)
    check(np.isin(state,range(5)).all(),'Invalid TSV state')
    return state

def context(logb):
    # 8 ms hop. Full current recording available, no other location used.
    x=gaussian_filter1d(logb,1.25,axis=1)
    med=np.median(x,axis=1,keepdims=True)
    q=np.maximum(.3,np.percentile(x,75,axis=1,keepdims=True)-np.percentile(x,25,axis=1,keepdims=True))
    x=np.clip((x-med)/q,-4,4).T.astype('float32')
    offsets=np.array([-65,-50,-40,-32,-26,-21,-16,-12,-8,-4,0,4,8,12,16,21,26,32,40,50,65])
    return x[np.clip(np.arange(len(x))[:,None]+offsets,0,len(x)-1)].reshape(len(x),-1)

def decode(prob):
    # Viterbi on cyclic S1 -> systole -> S2 -> diastole. Any initial/final phase.
    scores=np.log(np.maximum(prob,1e-7))
    cost=scores[0].copy()
    back=np.zeros(prob.shape,bool)
    for i in range(1,len(scores)):
        advance=cost[[3,0,1,2]]-4.
        back[i]=advance>cost
        cost=np.maximum(cost,advance)+scores[i]
    path=np.empty(len(scores),int)
    path[-1]=cost.argmax()
    for i in range(len(path)-1,0,-1):
        path[i-1]=(int(path[i])-int(back[i,path[i]]))%4
    return path+1

def train_seg(z,rows):
    rng=np.random.default_rng(SEED)
    xx=[]; yy=[]; used=set()
    for r in rows.itertuples():
        t,l,_=spectrum(z.read(r.path))
        y=annotations(z,r.path,t)
        ix=np.flatnonzero(y>0)
        if len(ix)<50:continue
        ix=rng.choice(ix,min(600,len(ix)),replace=False)
        xx.append(context(l)[ix]);yy.append(y[ix]);used.add(r.person)
    check(len(used)>10,'Insufficient disjoint training records')
    x=np.concatenate(xx);y=np.concatenate(yy)
    net=MLPClassifier(hidden_layer_sizes=(96,48),batch_size=512,alpha=.01,random_state=SEED)
    print('Segmenter training',len(used),'people',len(y),'frames',flush=True)
    for epoch in range(20):
        net.partial_fit(x,y,classes=np.arange(1,5))
        if epoch%5==4: print('Epoch',epoch+1,round(net.loss_,4),flush=True)
    return net,dict(people=len(used),recordings=len(xx),frames=len(y))

def make_auto(z,aux,rows):
    net,info=train_seg(z,aux)
    features=[]; cm=[];counts=[]
    for i,r in enumerate(rows.itertuples(),1):
        t,l,b=spectrum(z.read(r.path))
        auto=decode(net.predict_proba(context(l)))
        features.append(phase34(l,b,auto))
        counts.append(np.bincount(auto,minlength=5)[1:])
        # Evaluation only. No test annotation can alter the feature vector or inclusion.
        truth=annotations(z,r.path,t)
        valid=truth>0
        cm.append(np.bincount(4*(truth[valid]-1)+auto[valid]-1,minlength=16).reshape(4,4))
        if i%200==0:print('Audio',i,'/',len(rows),flush=True)
    return np.array(features),np.array(cm),np.array(counts),info

def save_np(path,**kw):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**kw)
    tmp.replace(path)

def prepare(root,v,d,w,cache):
    first=w[(w['take']==1)&w.site.isin(S)].copy()
    aux=d[(d.Campaign=='CC2014')&(~d.four)&(~d.person.isin(v.person))]
    aux=first.merge(aux[['visit','person']],on=['visit','person'],validate='m:1')
    target=first.set_index(['visit','site']).loc[pd.MultiIndex.from_product([v.visit,S])]
    check(not set(aux.person)&set(v.person) and not set(aux.pcm_hash)&set(target.pcm_hash),'Auxiliary overlap')
    check(len(target)==2340,'Missing first takes')
    file=cache/'auto.npz'
    if not file.exists():
        with tempfile.TemporaryDirectory() as td:
            raw=Path(td)/'raw.zip'
            shutil.copyfile(root.parent/'01_Raw/CirCor_1.0.3.zip',raw)
            check(sha(raw)==SHA,'Raw archive mismatch')
            with zipfile.ZipFile(raw) as z:
                X,C,N,info=make_auto(z,aux,target)
            save_np(file,X=X,C=C,N=N,info=json.dumps(info))
    with np.load(file,allow_pickle=False) as q:
        X,C,N,info=q['X'],q['C'],q['N'],json.loads(str(q['info']))
    check(X.shape==(2340,34) and not np.isinf(X).any(),'Auto feature error')
    print('Auxiliary training',info,flush=True)
    stats=[]
    for campaign in ['All','CC2014','CC2015']:
        for j,site in enumerate(S+['All']):
            ix=np.ones(len(X),bool)
            if campaign!='All':ix &= np.repeat(v.Campaign.values==campaign,4)
            if j<4:ix &= np.arange(len(X))%4==j
            m=C[ix].sum(0)
            f1=2*m.diagonal()/np.maximum(1,m.sum(0)+m.sum(1))
            stats.append(dict(campaign=campaign,site=site,recordings=int(ix.sum()),
                no_reference=int((C[ix].sum((1,2))==0).sum()),missing_phase=int((N[ix]==0).any(1).sum()),
                frames=m.sum(),accuracy=m.trace()/max(1,m.sum()),macroF1=f1.mean(),
                S1=f1[0],systole=f1[1],S2=f1[2],diastole=f1[3]))
    return np.concatenate([X.reshape(-1,4,34),np.tile(np.eye(4),(len(v),1,1))],axis=2),pd.DataFrame(stats),info

def model_scores(v,L,Y,X,cache,ref):
    G=v.person.to_numpy()
    old=v.Campaign.eq('CC2014').to_numpy()
    new=~old & ~np.isin(G,G[old])
    jobs=[('Temporal',0,old,new)]+[('Grouped04',k,v.fold.values!=k,v.fold.values==k) for k in range(1,6)]
    def predict(a,b):
        check(not set(G[a])&set(G[b]),'Fold overlap')
        clf=hist().fit(X[a].reshape(-1,38),L[a].ravel())
        return clf.decision_function(X[b].reshape(-1,38)).reshape(-1,4)
    parts=[]
    for design,k,tr,te in jobs:
        path=cache/f'{design}_{k}_Phase34.npz'
        print('Classifier',design,k,flush=True)
        if not path.exists():
            ix=np.flatnonzero(tr)
            z=np.full((len(ix),4),np.nan)
            for a,b in StratifiedGroupKFold(3,shuffle=True,random_state=SEED).split(ix,Y[ix],G[ix]):
                z[b]=predict(ix[a],ix[b])
            save_np(path,z=z,test=predict(ix,np.flatnonzero(te)))
        part=pd.DataFrame(dict(design=design,y=Y[te],person=G[te],visit=v.visit.values[te]))
        for key,folder in [('Auto',cache),('TSV',ref)]:
            with np.load(folder/path.name,allow_pickle=False) as q:part[key]=q['test'].max(1)
        parts.append(part)
    scores=pd.concat(parts,ignore_index=True)
    out=[]
    for design,g in scores.groupby('design'):
        for key in ['Auto','TSV']:
            out.append(dict(design=design,source=key,n=len(g),AUROC=roc_auc_score(g.y,g[key]),AP=average_precision_score(g.y,g[key])))
    return pd.DataFrame(out),scores

def run07(root):
    v,L,Y,D,d,w=load_data(root)
    ref=root/'05_Diagnostics'/'Private'/'fits_v1_1.6.1'
    check(ref.exists(),'Missing Phase34 cache from step 05')
    base=root/'07_Auto'
    cache=base/'Private'/('v1_'+sklearn.__version__+'_'+scipy.__version__)
    cache.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=2):
        X,seg,info=prepare(root,v,d,w,cache)
        auc,raw=model_scores(v,L,Y,X,cache,ref)
        auto,ad=evaluate(v,Y,D,cache)
        tsv,td=evaluate(v,Y,D,ref)
    for design,tp,fp in [('Grouped04',111,144),('Temporal',68,169)]:
        q=tsv['Metrics'].query("policy=='All4' and FN_cost==10 and design==@design").iloc[0]
        check(q.TP==tp and q.FP==fp,'Reference mismatch')
    out=base/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    (out/'Private').mkdir(parents=True)
    raw.to_csv(out/'Private'/'Discrimination.csv',index=False)
    pd.concat([ad.assign(source='Auto'),td.assign(source='TSV')]).to_csv(out/'Private'/'Decisions.csv.gz',index=False)
    tables={'Segmentation':seg,'RawDiscrimination':auc}
    for key in auto:
        tables[key]=pd.concat([auto[key].assign(source='Auto'),tsv[key].assign(source='TSV')])
    notes="""Exploratory comparison after both campaigns had been studied. No external validation.
The segmenter is trained with phase annotations only on disjoint incomplete 2014 visits.
At inference only current site audio enters automatic Phase34. Target TSVs score segmentation on labeled frames only.
Frame F1 is pooled by recording site and campaign, not an event timing score. Missing predicted phases remain as NaN for HGB.
TSV comparator uses frozen step 05 margins. Raw AUROC and AP use maximum site margin. Policies are fitted separately per source.
As in step 06, fixed order searches 24 permutations, adaptive changes continuation only. First site is shared within source.
Paired intervals compare adaptive minus baseline WITHIN source, conditional on predictions, not Auto versus TSV.
Costs hypothetical FP=1, FN=10 (5,20 scenarios), audio=.02/20s. Savings concern duration, not clinical workflow.
Training target 90 percent sensitivity is not guaranteed at test. No clinical equivalence claim."""
    report=out/'CirCor_07_Review.zip'
    with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as z:
        for key,df in tables.items():z.writestr(key+'.csv',df.to_csv(index=False))
        z.writestr('Readme.txt',notes)
        z.writestr('Config.json',json.dumps(dict(auxiliary=info,seed=SEED,sklearn=sklearn.__version__,scipy=scipy.__version__,inputs=EXPECTED),indent=2))
    print(auc.round(4).to_string(index=False))
    print(tables['Metrics'].query("FN_cost==10 and source=='Auto'").round(4).to_string(index=False))
    print('Saved',report)
    return report
if __name__=='__main__':
    from google.colab import drive,files
    if not Path('/content/drive/MyDrive').exists():drive.mount('/content/drive')
    report=run07(Path('/content/drive/MyDrive/Healthcare_Research_Bank/CirCor_Adaptive_Study'))
    try:files.download(str(report))
    except Exception as e:print('Download from the saved Drive path',e)
