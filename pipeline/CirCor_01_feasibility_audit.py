"""CirCor 01 | Feasibility audit only. No model fitting or policy selection."""
from pathlib import Path
from datetime import datetime,timezone
import zipfile,hashlib,io,json,wave,shutil,tempfile
from collections import Counter
import pandas as pd
import numpy as np
from openpyxl.styles import Font,PatternFill
from openpyxl.utils import get_column_letter

EXPECTED='8c8126c36f3b566b898a4d16f78e2370790fe2eec85a0ac30f7cb2109b23616d'
SITES=['AV','PV','TV','MV']
def check(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def audit(raw,out):
    check(raw.is_file(),f'Archive not found: {raw}')
    check(sha(raw)==EXPECTED,'Archive differs from the audited CirCor 1.0.3 release.')
    private=out/'Private';private.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(raw) as z:
        members=z.namelist()
        paths=[p for p in members if Path(p).name=='training_data.csv']
        check(len(paths)==1,'Expected a single metadata file')
        d=pd.read_csv(io.BytesIO(z.read(paths[0])),dtype=str)
        d=d.rename(columns={'Patient ID':'visit','Additional ID':'other','Recording locations:':'sites','Murmur locations':'heard'})
        check(len(d)==942 and d.visit.is_unique and d.visit.notna().all(),'Unexpected visit IDs')
        ids=set(d.visit);links=dict(zip(d.visit,d.other.fillna(d.visit)))
        check(all(j in ids and links[j]==i for i,j in links.items()),'Nonreciprocal Additional ID')
        d['person']=[min(i,links[i]) for i in d.visit]
        check(d.groupby('person').Sex.nunique().max()==1,'Review sex conflict in links')
        expected=Counter((i,k) for i,s in zip(d.visit,d.sites) for k in s.split('+'))
        wav=sorted(p for p in members if p.lower().endswith('.wav'))
        records=[]
        for j,p in enumerate(wav,1):
            i,k=Path(p).stem.split('_')[:2]
            with wave.open(io.BytesIO(z.read(p)),'rb') as w:
                rate=w.getframerate();n=w.getnframes()
                check(rate==4000 and w.getnchannels()==1 and w.getsampwidth()==2 and n>0,'Unexpected WAV format: '+p)
                pcm=w.readframes(n)
            x=np.frombuffer(pcm,dtype='<i2')
            check(len(x)==n,'Truncated WAV: '+p)
            records.append(dict(visit=i,site=k,path=p,seconds=n/rate,flat=int(np.ptp(x.astype(float))==0),
                                clip_fraction=np.mean((x==32767)|(x==-32768)),pcm_hash=hashlib.sha256(pcm).hexdigest()))
            if j%500==0:print('Checked WAV',j,'/',len(wav),flush=True)
    audio=pd.DataFrame(records)
    check(Counter(zip(audio.visit,audio.site))==expected,'WAV and metadata counts differ')
    audio['person']=audio.visit.map(dict(zip(d.visit,d.person)))
    audio['take']=audio.groupby(['visit','site']).cumcount()+1
    audio['standard']=audio.site.isin(SITES)
    audio['cross_person_copy']=audio.groupby('pcm_hash').person.transform('nunique')>1
    std=audio[audio.standard].copy()
    d['pattern']=d.sites.map(lambda v:'+'.join(s for s in SITES if s in v.split('+')))
    d['four']=d.pattern.eq('+'.join(SITES))
    d['known']=d.Murmur.isin(['Present','Absent'])
    d['repeat_visit']=d.duplicated('person',keep=False)
    d['repeat_site']=d.visit.isin(std.loc[std['take']>1,'visit'])
    d['site_conflict']=[not set(h.split('+')).issubset(set(s.split('+'))) if pd.notna(h) else m=='Present'
                         for s,h,m in zip(d.sites,d.heard,d.Murmur)]
    d['all_standard_seconds']=d.visit.map(std.groupby('visit').seconds.sum())
    d['first_take_seconds']=d.visit.map(std[std['take']==1].groupby('visit').seconds.sum())
    d['flat_standard']=d.visit.isin(std.loc[std.flat==1,'visit'])
    d['duplicate_audio_flag']=d.visit.isin(std.loc[std.cross_person_copy,'visit'])
    # Use earliest complete visit as a descriptive sensitivity cohort. No labels used to choose visits.
    first=d[d.four].sort_values(['Campaign','visit']).drop_duplicates('person')
    def counts(label,g):
        pos=g.Murmur.eq('Present')
        return dict(cohort=label,visits=len(g),linked_people=g.person.nunique(),positive_visits=int(pos.sum()),
                    people_with_positive_visit=g.loc[pos,'person'].nunique(),absent=int(g.Murmur.eq('Absent').sum()),
                    unknown=int(g.Murmur.eq('Unknown').sum()),abnormal_outcome=int(g.Outcome.eq('Abnormal').sum()),
                    positive_pct_known=100*pos.sum()/max(1,g.known.sum()),repeat_site_visits=int(g.repeat_site.sum()))
    cohorts=pd.DataFrame([counts('All',d),counts('Four sites',d[d.four]),counts('Incomplete',d[~d.four]),
                         counts('Four sites known',d[d.four&d.known]),counts('First complete visit',first)])
    tables={'Cohorts':cohorts}
    for col in ['pattern','Age','Sex','Campaign','Outcome','Murmur']:
        rows=[]
        for (k,f),g in d.groupby([col,'four'],dropna=False):
            rows.append(dict(complete=bool(f),**counts(str(k),g)))
        tables[col]=pd.DataFrame(rows).rename(columns={'cohort':col})
    sites=[]
    for group,g in [('All',d),('Four sites',d[d.four])]:
        for k in SITES+['Phc']:
            a=audio[(audio.site==k)&audio.visit.isin(g.visit)]
            v=g[g.visit.isin(a.visit)]
            pos=v.Murmur.eq('Present')
            sites.append(dict(cohort=group,site=k,visits=len(v),recordings=len(a),extra_takes=len(a)-len(v),
                 positive_visits=int(pos.sum()),annotated_here=int((pos&v.heard.fillna('').str.split('+').map(lambda t:k in t)).sum()),
                 median_file_seconds=a.seconds.median(),flat_files=int(a.flat.sum())))
    tables['Sites']=pd.DataFrame(sites)
    tables['Duration_seconds']=d.loc[d.four,['first_take_seconds','all_standard_seconds']].describe().T.reset_index()
    tables['Linkage']=d.groupby('person').agg(visits=('visit','size'),complete_visits=('four','sum'),
        distinct_murmur_labels=('Murmur','nunique')).value_counts().rename('people').reset_index()
    tables['Notes']=pd.DataFrame({'Interpretation':[
        'Visits sharing Additional ID form one participant group. Never split a group across training and test.',
        'Complete means all four standard locations within the same visit. Phc is optional.',
        'Unknown remains a separate label. Positive percentages exclude Unknown.',
        'Participant counts may overlap across visit categories. First complete visit is descriptive only.',
        'First take uses filename order within a site, not verified acquisition order.',
        'Seconds describe stored audio. No setup, repositioning, clinician time or real-world savings are measured.',
        'Location annotations describe audibility. Do not expose unseen locations, labels or total duration to the policy.',
        'Murmur and clinical Outcome are separate endpoints. Technical checks do not establish clinical validity.']})
    d.to_csv(private/'visits.csv',index=False);audio.to_csv(private/'audio_index.csv',index=False)
    checks=dict(flat_files=int(audio.flat.sum()),cross_person_duplicate_files=int(audio.cross_person_copy.sum()),
                annotation_conflicts=int(d.site_conflict.sum()))
    summary=dict(status='REVIEW_FLAGS' if any(checks.values()) else 'TECHNICAL_CHECKS_PASSED',
        archive_sha256=EXPECTED,wav_files=len(audio),linked_pairs=int(d.repeat_visit.sum()//2),
        checks=checks,cohorts=json.loads(cohorts.to_json(orient='records')),models_fitted=0)
    (out/'Summary.json').write_text(json.dumps(summary,indent=2))
    book=out/'CirCor_01_Audit.xlsx'
    with pd.ExcelWriter(book,engine='openpyxl') as w:
        for name,t in tables.items():
            t.to_excel(w,sheet_name=name,index=False)
            ws=w.sheets[name];ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
            for j,c in enumerate(t.columns,1):
                ws.column_dimensions[get_column_letter(j)].width=max(16,len(str(c))+4,max(len(str(v))+3 for v in t[c]))
                h=ws.cell(1,j);h.fill=PatternFill('solid',fgColor='15596B');h.font=Font(color='FFFFFF',bold=True)
    report=out/'CirCor_01_Review.zip'
    with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(book,book.name);z.write(out/'Summary.json','Summary.json')
        for name,t in tables.items():z.writestr(name+'.csv',t.to_csv(index=False))
    print(cohorts.round(2).to_string(index=False));print(summary['status'],checks)
    return report

def main():
    from google.colab import drive,files
    if not Path('/content/drive/MyDrive').exists():drive.mount('/content/drive')
    root=Path('/content/drive/MyDrive/Healthcare_Research_Bank')
    out=root/'CirCor_Adaptive_Study'/'01_Audit'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    with tempfile.TemporaryDirectory() as tmp:
        local=Path(tmp)/'CirCor.zip'
        shutil.copyfile(root/'01_Raw'/'CirCor_1.0.3.zip',local)
        report=audit(local,out)
    print('Saved on Drive:',report)
    try:files.download(str(report))
    except Exception as e:print('Download the saved ZIP from Drive.',e)
if __name__=='__main__':main()
