# CirCor 03 | Feasibility check: can an acoustic model stop early on murmur-absent visits?
# Exploratory pilot. Results must be disclosed in any later registration as already observed.
# Inputs : CirCor_1.0.3.zip on Drive (SHA-256 checked)
# Output : CirCor_03_Review.zip (tables, figure, readme) saved next to the CirCor zip
import os, re, io, json, zipfile, hashlib, glob, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.io import wavfile
from scipy import signal
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib
import matplotlib.pyplot as plt

SEED = 711
SITES = ['AV', 'PV', 'TV', 'MV']
ORDERS = {'TV>PV>AV>MV': ['TV', 'PV', 'AV', 'MV'], 'TV>AV>MV>PV': ['TV', 'AV', 'MV', 'PV']}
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


def run(zip_path, workdir='/content/circor', out_dir=None):
    t0 = time.time()
    zip_path = Path(zip_path)
    got = sha256(zip_path)
    assert got == SHA, f'SHA-256 mismatch: {got}'
    print('Verified CirCor 1.0.3 zip')
    root = extract(zip_path, workdir)
    d, data_dir = visit_table(root)
    print('Visits', len(d), '| people', d.person.nunique(), '| murmur', d.Murmur.value_counts().to_dict())
    known = d[d.Murmur.isin(['Present', 'Absent'])].copy()

    # ---------- site-level records (first take per site) ----------
    rows = []
    for v in known.itertuples():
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

    # ---------- person-grouped folds over visits ----------
    vis = known[['pid', 'person', 'Murmur', 'complete']].copy()
    vis['y'] = (vis.Murmur == 'Present').astype(int)
    vis['fold'] = -1
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(vis, vis.y, vis.person), 1):
        vis.iloc[te, vis.columns.get_loc('fold')] = k
    R = R.merge(vis[['pid', 'fold']], on='pid')
    R['p'] = np.nan
    for k in range(1, 6):
        tr, te = R.fold != k, R.fold == k
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                           min_samples_leaf=20, class_weight='balanced', random_state=SEED)
        m.fit(R.loc[tr, feat_cols], R.loc[tr, 'y_site'])
        R.loc[te, 'p'] = m.predict_proba(R.loc[te, feat_cols])[:, 1]

    # ---------- evaluation on complete visits ----------
    C = R[R.complete].copy()
    W = C.pivot(index='pid', columns='site', values='p')[SITES]
    S = C.pivot(index='pid', columns='site', values='seconds')[SITES]
    V = vis.set_index('pid').loc[W.index]
    y, fold = V.y.to_numpy(), V.fold.to_numpy()
    print('Complete visits', len(W), '| positive', int(y.sum()))

    site_auc = []
    for s in SITES:
        q = C[C.site == s]
        site_auc.append({'site': s, 'n': len(q), 'site_pos': int(q.y_site.sum()),
                         'AUROC_site_label': roc_auc_score(q.y_site, q.p), 'AP_site_label': average_precision_score(q.y_site, q.p),
                         'AUROC_visit_label': roc_auc_score(q.y_visit, q.p)})
    site_auc = pd.DataFrame(site_auc)
    protos = {'TV': ['TV'], 'PV+TV': ['PV', 'TV'], 'All four': SITES}
    visit_auc = pd.DataFrame([{'protocol': k, 'AUROC': roc_auc_score(y, W[v].max(1)), 'AP': average_precision_score(y, W[v].max(1))} for k, v in protos.items()])

    P = W.to_numpy(); SEC = S.to_numpy()
    def simulate(order, t, tau, idx=None):
        cols = [SITES.index(s) for s in order]
        p = P[:, cols]; sec = SEC[:, cols]
        idx = np.arange(len(p)) if idx is None else idx
        p, sec, yy = p[idx], sec[idx], y[idx]
        run_max = np.maximum.accumulate(p, axis=1)
        n_sites = np.full(len(p), 4)
        for i in range(len(p)):
            for k in range(4):
                if run_max[i, k] >= t or (k < 3 and run_max[i, k] < tau):
                    n_sites[i] = k + 1
                    break
        final = run_max[np.arange(len(p)), n_sites - 1]
        pred = final >= t
        secs = np.array([sec[i, :n].sum() for i, n in enumerate(n_sites)])
        return {'sens': pred[yy == 1].mean(), 'spec': 1 - pred[yy == 0].mean(), 'mean_sites': n_sites.mean(),
                'mean_sites_neg': n_sites[yy == 0].mean(), 'mean_sites_pos': n_sites[yy == 1].mean(),
                'seconds': secs.mean(), 'seconds_all4': sec.sum(1).mean(), 'missed_vs_all4': int(((run_max[:, 3] >= t) & ~pred & (yy == 1)).sum())}

    def t_for_sens(idx, target):
        s = np.sort(P[idx][y[idx] == 1].max(1))
        return s[int(np.floor((1 - target) * len(s)))] if len(s) else 0.5

    # descriptive frontier on all complete visits (threshold fixed for the all-four protocol)
    t_all = t_for_sens(np.arange(len(P)), SENS_TARGET)
    front = []
    for oname, order in ORDERS.items():
        for tau in np.unique(np.r_[0, np.quantile(P.ravel(), np.linspace(0, 0.99, 100))]):
            if tau > t_all:
                continue
            front.append({'order': oname, 'tau': tau, 't': t_all, **simulate(order, t_all, tau)})
    front = pd.DataFrame(front)
    fixed = []
    for k, v in protos.items():
        pred = W[v].max(1).to_numpy() >= t_all
        fixed.append({'protocol': k, 't': t_all, 'sens': pred[y == 1].mean(), 'spec': 1 - pred[y == 0].mean(), 'mean_sites': len(v),
                      'seconds': S[v].sum(1).mean()})
    fixed = pd.DataFrame(fixed)

    # nested: choose t and tau on the other four folds, apply to the held-out fold
    nested = []
    for oname, order in ORDERS.items():
        for k in range(1, 6):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            t = t_for_sens(tr, SENS_TARGET)
            base = simulate(order, t, 0.0, tr)['sens']
            best_tau = 0.0
            for tau in np.unique(np.quantile(P[tr].ravel(), np.linspace(0, 0.99, 100))):
                if tau <= t and simulate(order, t, tau, tr)['sens'] >= base - MAX_LOSS:
                    best_tau = max(best_tau, tau)
            r = simulate(order, t, best_tau, te); r0 = simulate(order, t, 0.0, te)
            pv = (W.iloc[te][['PV', 'TV']].max(1).to_numpy() >= t)
            nested.append({'order': oname, 'fold': k, 't': t, 'tau': best_tau, 'n': len(te), 'pos': int(y[te].sum()),
                           'sens_adaptive': r['sens'], 'spec_adaptive': r['spec'], 'sites_adaptive': r['mean_sites'], 'seconds_adaptive': r['seconds'],
                           'sens_all4': r0['sens'], 'spec_all4': r0['spec'], 'seconds_all4': r0['seconds_all4'],
                           'sens_PVTV': pv[y[te] == 1].mean(), 'spec_PVTV': 1 - pv[y[te] == 0].mean(), 'missed_vs_all4': r['missed_vs_all4']})
    nested = pd.DataFrame(nested)
    summ = nested.groupby('order').apply(lambda g: pd.Series({
        'visits': g.n.sum(), 'positives': g.pos.sum(),
        'sens_adaptive': np.average(g.sens_adaptive, weights=g.pos), 'sens_all4': np.average(g.sens_all4, weights=g.pos), 'sens_PVTV': np.average(g.sens_PVTV, weights=g.pos),
        'spec_adaptive': np.average(g.spec_adaptive, weights=g.n - g.pos), 'spec_all4': np.average(g.spec_all4, weights=g.n - g.pos), 'spec_PVTV': np.average(g.spec_PVTV, weights=g.n - g.pos),
        'mean_sites_adaptive': np.average(g.sites_adaptive, weights=g.n),
        'audio_saved_pct': 100 * (1 - np.average(g.seconds_adaptive, weights=g.n) / np.average(g.seconds_all4, weights=g.n)),
        'positives_missed_vs_all4': g.missed_vs_all4.sum()})).reset_index()

    print('\nSite AUROC (out-of-fold, complete visits)\n', site_auc.round(3).to_string(index=False))
    print('\nVisit AUROC by protocol\n', visit_auc.round(3).to_string(index=False))
    print('\nFixed protocols at the all-four threshold (descriptive)\n', fixed.round(3).to_string(index=False))
    print('\nNested held-out summary\n', summ.round(3).to_string(index=False))

    # ---------- figure ----------
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for (oname, g), c in zip(front.groupby('order'), ['#1F4E79', '#B5651D']):
        g = g.sort_values('mean_sites')
        ax.plot(g.mean_sites, 100 * g.sens, '-', color=c, lw=1.3, label=f'Adaptive, {oname}')
    for r, mk in zip(fixed.itertuples(), ['s', 'D', 'o']):
        ax.plot(r.mean_sites, 100 * r.sens, mk, color='#4D4D4D', ms=6, mfc='white')
        ax.annotate(r.protocol, (r.mean_sites, 100 * r.sens), xytext=(5, -10), textcoords='offset points', fontsize=8)
    ax.set_xlabel('Mean sites per visit'); ax.set_ylabel('Sensitivity, visit level (%)')
    ax.set_title('Out-of-fold sensitivity against sites used (descriptive)', loc='left', fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc='lower right'); ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()

    # ---------- save ----------
    out_dir = Path(out_dir or zip_path.parent / 'CirCor_03')
    out_dir.mkdir(parents=True, exist_ok=True)
    readme = ('CirCor 03 feasibility pilot. Exploratory; not a registered analysis.\n'
              f'One pooled HistGradientBoosting model on {len(feat_cols) - 4} hand-crafted spectral and segment features per site recording plus site one-hot, first take per site.\n'
              'Site label: murmur present at the visit and the site listed in Murmur locations. Unknown visits excluded.\n'
              f'Five person-grouped folds over known-label visits, seed {SEED}. Evaluation on complete four-site visits only.\n'
              'Adaptive rule: listen in a fixed order; stop and refer when the running maximum probability reaches t; '
              'stop and clear when it is below tau after 1, 2 or 3 sites; otherwise listen to all four.\n'
              f'Nested: t gives {SENS_TARGET:.0%} sensitivity for all four sites on the training folds; tau is the largest value '
              f'losing at most {MAX_LOSS:.1%} sensitivity versus all four sites on the training folds. Both applied unchanged to the held-out fold.\n'
              'Frontier and fixed-protocol tables use all complete visits with one threshold and are descriptive only.\n')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('Readme.txt', readme)
        for name, df in {'Site_AUROC': site_auc, 'Visit_AUROC': visit_auc, 'Fixed_protocols': fixed, 'Frontier': front,
                         'Nested_by_fold': nested, 'Nested_summary': summ}.items():
            z.writestr(f'{name}.csv', df.to_csv(index=False))
        z.writestr('Site_probabilities.csv', R[['pid', 'person', 'fold', 'site', 'y_site', 'y_visit', 'complete', 'seconds', 'p']].to_csv(index=False))
        png = io.BytesIO(); fig.savefig(png, dpi=300, bbox_inches='tight'); z.writestr('Frontier.png', png.getvalue())
    (out_dir / 'CirCor_03_Review.zip').write_bytes(buf.getvalue())
    plt.show()
    print(f'\nSaved {out_dir / "CirCor_03_Review.zip"} | total {time.time() - t0:.0f} s')
    return R, site_auc, visit_auc, fixed, front, nested, summ


if __name__ == '__main__':
    from google.colab import drive
    drive.mount('/content/drive')
    hits = [p for p in glob.glob('/content/drive/MyDrive/**/CirCor_1.0.3.zip', recursive=True)]
    assert hits, 'CirCor_1.0.3.zip not found under MyDrive'
    print('Using', hits[0])
    results = run(hits[0])