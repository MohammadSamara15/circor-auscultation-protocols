# CirCor 03 | CPU | primary cohort | no fitting or feature selection
import numpy as np, pandas as pd, scipy, hashlib, wave, io, zipfile, tempfile, shutil, json
from scipy import signal,fft
from pathlib import Path
from datetime import datetime,timezone
from threadpoolctl import threadpool_limits
sos=signal.butter(4,[25,800],fs=4000,btype='bandpass',output='sos')
freq=np.fft.rfftfreq(512,1/4000)
edges=700*(10**np.linspace(np.log10(1+25/700),np.log10(1+800/700),28)-1)
mel=np.array([np.maximum(0,np.minimum((freq-a)/(b-a),(c-freq)/(c-b))) for a,b,c in zip(edges,edges[1:],edges[2:])])
assert (mel.sum(1)>0).all()
eps=1e-20
def acoustic(blob,r):
    with wave.open(io.BytesIO(blob),'rb') as w:
        assert (w.getframerate(),w.getnchannels(),w.getsampwidth())==(4000,1,2)
        raw=w.readframes(w.getnframes())
    assert hashlib.sha256(raw).hexdigest()==r.pcm_hash
    x=np.frombuffer(raw,'<i2')/32768.
    v=signal.sosfiltfilt(sos,x)
    rms=np.sqrt(np.mean(v*v))
    assert rms>0 and len(v)>=400
    f=dict(qc_clip=np.mean((x>=32767/32768)|(x<=-1)),qc_zero=np.mean(x==0),
           qc_raw_rms=np.sqrt(np.mean(x*x)),qc_retained_power=np.mean(v*v)/(np.mean(x*x)+eps))
    v=v/rms
    f.update(time_zcr=np.mean(np.diff(np.signbit(v))),time_peak=np.max(abs(v)),
             time_abs=np.mean(abs(v)),time_fourth=np.mean(v**4))
    frames=np.lib.stride_tricks.sliding_window_view(v,400)[::200]
    power=abs(fft.rfft(frames*np.hanning(400),512,axis=1))**2
    p=power/(power.sum(1,keepdims=True)+eps)
    def stats(k,z):
        f[k+'_mean']=z.mean()
        f[k+'_sd']=z.std()
    env=np.sqrt(np.mean(frames**2,axis=1))
    stats('time_envelope',env)
    f['qc_low_energy']=np.mean(env<0.1)
    stats('spec_centroid',p@freq)
    stats('spec_entropy',-(p*np.log(p+eps)).sum(1))
    for a,b in [(25,75),(75,150),(150,250),(250,400),(400,600),(600,800)]:
        stats(f'spec_{a}_{b}',p[:,(freq>=a)&(freq<b)].sum(1))
    cep=fft.dct(np.log(power@mel.T+eps),type=2,norm='ortho',axis=1)
    for j in range(13): stats(f'mfcc_{j}',cep[:,j])
    # Five-level orthonormal Haar transform with end trimming.
    h=v[:len(v)//32*32]
    total=h@h+eps
    for j in range(1,6):
        a,b=h[::2],h[1::2]
        detail=(a-b)/np.sqrt(2)
        f[f'haar_D{j}']=detail@detail/total
        h=(a+b)/np.sqrt(2)
    f['haar_A5']=h@h/total
    return f

def run(audit,sim,archive,out):
    assert json.loads((audit/'Summary.json').read_text())['status']=='TECHNICAL_CHECKS_PASSED'
    d=pd.read_csv(audit/'Private/visits.csv')
    a=pd.read_csv(audit/'Private/audio_index.csv')
    folds=sim/'Private_folds.csv'
    g=pd.read_csv(folds)
    d=d[d.four & d.known][['visit','person','Murmur','heard']]
    assert len(g)==len(d)==585 and g.person.nunique()==556
    d=d.merge(g,on=['visit','person'],validate='1:1')
    assert len(d)==585 and d.groupby('person').fold.nunique().max()==1
    assert set(d.fold)==set(range(1,6)) and d.Murmur.eq('Present').sum()==120
    counts=d.assign(pos=d.Murmur.eq('Present')).groupby('fold').pos.agg(['size','sum'])
    with zipfile.ZipFile(sim/'CirCor_02_Review.zip') as z:
        q=pd.read_csv(z.open('Choices.csv')).query("policy=='Fixed1'").set_index('fold').sort_index()
    assert np.array_equal(counts.values,q[['test_visits','test_positive']].values)
    print('Frozen folds (visits, positives)',counts.values.tolist(),flush=True)
    sites=['AV','MV','PV','TV']
    rows=a[(a['take']==1)&a.site.isin(sites)].merge(d,on=['visit','person'],validate='m:1').sort_values(['visit','site'])
    assert len(rows)==2340 and not rows.duplicated(['visit','site']).any()
    assert rows.groupby('pcm_hash').fold.nunique().max()==1
    results=[]
    with threadpool_limits(limits=1),zipfile.ZipFile(archive) as z:
        for i,r in enumerate(rows.itertuples(index=False),1):
            results.append(acoustic(z.read(r.path),r))
            if i%200==0 or i==len(rows):print(i,'/',len(rows),flush=True)
    X=pd.DataFrame(results)
    assert np.isfinite(X.values).all()
    key=rows[['visit','site']].reset_index(drop=True)
    target=rows[['visit','site','person','fold','Murmur']].reset_index(drop=True)
    target['annotated_site']=[int(r.site in str(r.heard).split('+')) for r in rows.itertuples()]
    assert (target.groupby('visit').annotated_site.max()==target.groupby('visit').Murmur.first().eq('Present')).all()
    priv=out/'Private'
    priv.mkdir(parents=True,exist_ok=False)
    pd.concat([key,X],axis=1).to_csv(priv/'features.csv',index=False)
    target.to_csv(priv/'targets.csv',index=False)
    shutil.copyfile(folds,priv/folds.name)
    summary=dict(status='PASS',visits=len(d),people=d.person.nunique(),recordings=len(X),features=X.shape[1],
        models_fitted=0,fold_sha256=hashlib.sha256(folds.read_bytes()).hexdigest(),
        numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,
        protocol='First take per standard site. 25-800 Hz zero-phase Butterworth, RMS normalization per recording, 100 ms Hann windows, 50 ms hop, FFT 512, 26 mel bands, 13 cepstra, Haar level 5. QC separate by prefix. No clinical quality thresholds.')
    report=out/'CirCor_03_Review.zip'
    with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('Summary.json',json.dumps(summary,indent=2))
        z.writestr('Folds.csv',counts.to_csv())
        z.writestr('Features.csv',X.describe().T.assign(unique=X.nunique()).to_csv())
        z.writestr('Sites.csv',target.groupby('site').annotated_site.agg(['size','sum']).to_csv())
        z.writestr('QC.csv',X.filter(regex='^qc_').groupby(key.site).mean().to_csv())
    print(summary,report)
    return report

def main():
    from google.colab import drive,files
    if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
    root=Path('/content/drive/MyDrive/Healthcare_Research_Bank')
    base=root/'CirCor_Adaptive_Study'
    def latest(folder,name):
        found=sorted((base/folder).glob('*/'+name))
        if not found: raise FileNotFoundError(str(base/folder/name))
        print('Using',found[-1])
        return found[-1].parent
    audit=latest('01_Audit','Summary.json')
    sim=latest('02_Simulation','Private_folds.csv')
    out=base/'03_Features'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    with tempfile.TemporaryDirectory() as temp:
        local=Path(temp)/'audio.zip'
        shutil.copyfile(root/'01_Raw/CirCor_1.0.3.zip',local)
        result=run(audit,sim,local,out)
    try: files.download(str(result))
    except Exception as e: print('Use saved Drive ZIP',e)
if __name__=='__main__':main()
