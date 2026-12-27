# CirCor 12 | frozen decision regret analysis | one CPU cell
from pathlib import Path
from datetime import datetime, timezone
import hashlib, zipfile, io, shutil,tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HASH='f17c57d7361c92395ba47be3e5adfb560c49d0694a0598e08eb85f7def0fbc14'
K=['design','constraint','FN_cost','audio_cost_per_20s','prevalence']
EPS=1e-10
def check(x,msg):
    if not x: raise ValueError(msg)
def compute(src):
    raw=src.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==HASH,'Use the original CirCor_11_Review.zip')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        s=pd.read_csv(z.open('TrainingSelector.csv'))
        m=pd.read_csv(z.open('DecisionMap.csv'))
    check(len(s)==864 and not s.duplicated(K).any(),'Selector mismatch')
    check(len(m)==6048 and not m.duplicated(K+['policy']).any() and m.groupby(K).size().eq(7).all(),'Policy grid mismatch')
    for d in (s,m):
        p=d.prevalence
        expected=p*d.FN_cost*(1-d.sens)+(1-p)*(1-d.spec)+d.audio_cost_per_20s*d.seconds/20
        np.testing.assert_allclose(d.loss,expected,atol=1e-9,rtol=0)
        check((d.met==(d.sens+1e-12>=d.constraint/100)).all(),'Sensitivity flag mismatch')
    temp=s[s.design=='Temporal'].merge(m,left_on=K+['training_choices'],right_on=K+['policy'],validate='1:1')
    check(len(temp)==432,'Temporal choice mismatch')
    for col in ['sens','spec','seconds','loss']:
        np.testing.assert_allclose(temp[col+'_x'],temp[col+'_y'],atol=1e-9,rtol=0)
    feasible=m[m.met].copy()
    feasible['best']=feasible.groupby(K).loss.transform('min')
    winners=feasible[(feasible.loss-feasible.best).abs()<=EPS]
    oracle=winners.groupby(K).agg(best_feasible_loss=('best','first'),best_policies=('policy',lambda x:'|'.join(sorted(x))),ties=('policy','size')).reset_index()
    d=s.merge(oracle,on=K,how='left',validate='1:1')
    d['shortfall_pp']=(d.constraint-100*d.sens).clip(lower=0).where(~d.met,0)
    d['mixed_folds']=d.training_choices.map(lambda t:len(set(t.split('|')))>1)
    # A fold-specific selector is an eighth candidate and may outperform all seven single-family strategies.
    diff=(d.loss-d.best_feasible_loss).where(d.met)
    diff=diff.mask(diff.abs()<=EPS,0.)
    check(not ((diff<0)&~d.mixed_folds).any(),'Unexpected negative gap for a single policy')
    d['signed_gap']=diff
    d['regret']=diff.clip(lower=0)
    d['relative_regret_pct']=100*d.regret/d.best_feasible_loss.where(d.best_feasible_loss>EPS)
    d['per_1000']=1000*d.regret
    d['status']=np.select([~d.met,d.best_feasible_loss.isna(),diff<0,diff==0],
        ['Below floor','No feasible comparator','Lower than seven','Lowest or tied'],default='Excess cost')
    check(d.loc[~d.met,'regret'].isna().all(),'Infeasible rows must not receive zero regret')
    def summary(keys):
        a=d.assign(valid=d.regret.notna(),violated=~d.met,excess=d.regret>EPS,
                   better=d.signed_gap<0,short=d.shortfall_pp.where(~d.met))
        return a.groupby(keys,as_index=False).agg(scenarios=('loss','size'),met=('met','sum'),
            violations=('violated','sum'),mean_shortfall_pp_if_violated=('short','mean'),
            evaluable=('valid','sum'),lower_than_seven=('better','sum'),excess_count=('excess','sum'),
            mean_regret=('regret','mean'),median_regret=('regret','median'),
            p90_regret=('regret',lambda x:x.dropna().quantile(.9) if x.notna().any() else np.nan),
            max_regret=('regret','max'),mean_relative_pct=('relative_regret_pct','mean'),
            median_relative_pct=('relative_regret_pct','median'))
    main=summary(K[:2])
    return {'Summary':main,'Scenarios':d,'Violations':d[~d.met],
        'TemporalByChoice':summary(['design','constraint','training_choices']).query("design=='Temporal'"),
        'ByPrevalence':summary(K[:2]+['prevalence']),'ByTimePrice':summary(K[:2]+['audio_cost_per_20s']),
        'ByMissPrice':summary(K[:3]),'ByFoldMix':summary(K[:2]+['mixed_folds'])}

def build(src,out):
    t=compute(src);a=t['Summary'];d=t['Scenarios']
    out.mkdir(exist_ok=True,parents=True)
    notes="""CirCor 12 | Exploratory post hoc decision analysis
Unit: one prevalence, false-negative price, audio price and sensitivity floor in a given evaluation design.
Each floor has 144 equally weighted scenarios. These are not independent samples. No scenario-level inference.
The training selector is frozen. Seven comparator families use their own training-selected operating points.
The benchmark is the least costly of those seven achieving the observed test floor. It is a retrospective reference only.
Signed gap = selector loss minus benchmark loss, conditional on both being feasible.
Regret = positive part of signed gap, equivalent to including the selector itself among the candidates.
Grouped CV can combine different families by fold, so negative signed gaps are preserved and flagged.
Temporal selection is one family per scenario. Ties use a tolerance of 1e-10.
Floor violations have missing regret, never zero. Shortfall is in sensitivity percentage points.
Relative regret (%) uses best feasible comparator loss as denominator. Means average scenario-specific ratios.
Loss is hypothetical in false-positive units per visit, not currency. Per 1000 scales this loss gap by 1000.
The original costs, prevalence weighting and selected policies are unchanged. Both campaigns informed development.
No paired regret confidence intervals can be reconstructed from aggregate step 11 summaries alone.
"""
    with pd.ExcelWriter(out/'CirCor_12_Tables.xlsx',engine='openpyxl') as writer:
        from openpyxl.styles import PatternFill,Font
        from openpyxl.utils import get_column_letter
        for key,df in dict(Guide=pd.DataFrame({'Interpretation':notes.splitlines()}),**t).items():
            df.to_excel(writer,sheet_name=key,index=False)
            ws=writer.sheets[key];ws.freeze_panes='C2' if key!='Guide' else 'A2'
            ws.auto_filter.ref=ws.dimensions
            for j,col in enumerate(df.columns,1):
                ws.column_dimensions[get_column_letter(j)].width=145 if key=='Guide' else min(75,max(15,len(col)+4,df[col].astype(str).str.len().max()+2))
                c=ws.cell(1,j);c.fill=PatternFill('solid',fgColor='15485B');c.font=Font(bold=True,color='FFFFFF')
                if df[col].dtype.kind=='f':
                    for cell in list(ws.columns)[j-1]:cell.number_format='0.0000'
    fig,axs=plt.subplots(2,2,figsize=(11,7.5))
    for j,(key,title) in enumerate([('Grouped04','Grouped cross-validation'),('Temporal','Temporal evaluation')]):
        h=a[a.design==key].sort_values('constraint');x=np.arange(3)
        ax=axs[0,j];ax.set_title(title,weight='bold',color='#173653')
        ax.bar(x,h.met,color='#087F78',width=.6);ax.bar(x,h.violations,bottom=h.met,color='#DFA46A',width=.6)
        for i,n in enumerate(h.met):ax.text(i,n/2,f'{n}/144',ha='center',va='center',color='white',weight='bold')
        ax.set_ylim(0,150);ax.set_ylabel('Scenarios')
        ax=axs[1,j]
        ax.bar(x,h.mean_relative_pct,color='#234C70',width=.6)
        for i,y in enumerate(h.mean_relative_pct):ax.text(i,y,f'{y:.1f}%',ha='center',va='bottom')
        ax.set_ylabel('Mean relative regret (%)');ax.set_xlabel('Sensitivity floor')
        for ax in axs[:,j]:
            ax.set_xticks(x,['85%','90%','95%']);ax.spines[['top','right']].set_visible(False)
    for ax in axs[1]:ax.set_ylim(0,max(1,1.25*a.mean_relative_pct.max()))
    fig.suptitle('Training-selected policies under sensitivity constraints',fontsize=16,weight='bold')
    fig.text(.5,.025,'Teal = floor met. Amber = floor missed. Regret averages only eligible scenarios and uses hypothetical costs.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.96))
    for ext in ['pdf','png']:fig.savefig(out/('CirCor_12_Regret.'+ext),dpi=320)
    plt.close(fig)
    report=out/'CirCor_12_Review.zip'
    with zipfile.ZipFile(report,'w',zipfile.ZIP_DEFLATED) as z:
        for k,df in t.items():z.writestr(k+'.csv',df.to_csv(index=False))
        for f in out.glob('CirCor_12_*'):
            if f.suffix in ['.pdf','.png','.xlsx']:z.write(f,f.name)
        z.writestr('Readme.txt',notes+'\nSource SHA256 '+HASH)
    print(a.round(4).to_string(index=False));print(report)
    return report
def main12():
    from google.colab import drive,files
    if not Path('/content/drive/MyDrive').exists():drive.mount('/content/drive')
    root=Path('/content/drive/MyDrive/Healthcare_Research_Bank/CirCor_Adaptive_Study')
    for src in sorted((root/'11_Decision').glob('*/CirCor_11_Review.zip'),reverse=True):
        if hashlib.sha256(src.read_bytes()).hexdigest()==HASH:break
    else:
        print('Upload the original CirCor_11_Review.zip')
        uploaded=files.upload()
        src=Path('/content/circor11_input.zip')
        src.write_bytes(next(v for v in uploaded.values() if hashlib.sha256(v).hexdigest()==HASH))
    report=build(src,root/'12_Regret'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    try:files.download(str(report))
    except Exception as exc:print('Use the saved Drive ZIP',exc)
if __name__=='__main__':main12()
