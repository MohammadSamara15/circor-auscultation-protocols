# CirCor 10 | sensitivity-matched comparison and decision map | Colab CPU
# Exploratory. Uses the frozen step 07 automatic Phase34 margins. No refitting of any acoustic model.
# Thresholds and stopping rules are always chosen on training scores; held-out scores are only scored.
import numpy as np, pandas as pd, hashlib, json, zipfile, itertools, io
from pathlib import Path
from datetime import datetime, timezone
import matplotlib
import matplotlib.pyplot as plt

S = ['TV', 'PV', 'AV', 'MV']
EXPECTED = {'Private_folds.csv': '1017e4e1125f7710ec715e344b72c784209f28229eeb6bbca72cd71acbe95fad', 'features.csv': 'ac3d1b73426a2b036b54b1130bf80a1474bcb3391b97be6c96acd486f15d3a02', 'targets.csv': '77a4b112e1a1459251b53c8cd5d2f0f762389c6089767507296224e769b9e10f', 'visits.csv': '961db436be0e1a5e1b3d88681f0f8be1b23564d3386a5fe1a04d4f97c1306bd7', 'audio_index.csv': 'df4fa4f6a9b7a7969b8c1113951cef4685128c685f36b0bd1647cbceccca50db'}
CACHE07 = {'Temporal_0_Phase34.npz': '23ee1fafe44d836c74f1435eaae0716818f638cf7fe440d0a91b143b9160b335', 'Grouped04_1_Phase34.npz': '222cae404e72a688121847ab150aba8deab23eefd944590f2d077c626e8ffe0c', 'Grouped04_2_Phase34.npz': '70426f9a6e3535c54deaf9cc18a47bb8c58c243a0424487a03283aeff7848449', 'Grouped04_3_Phase34.npz': '4c237370f8bd8ccbca47956656ceba56a29faa963050014d08562b8eacdd8885', 'Grouped04_4_Phase34.npz': '7123af62160b27713881d9cf80053efa4f843c9545db9ddd041aa27edfe413a6', 'Grouped04_5_Phase34.npz': '5da806c014cdfe468f56782129de17c475d5fcac409026519f245be2be39b97a'}
GOALS = list(range(70, 100))                 # training sensitivity targets, percent
POLICIES = ['All4', 'TV_PV', 'SelectedPair', 'TV', 'FixedStage']
MATCH = [0.85, 0.90, 0.95]                   # held-out sensitivities for matched specificity
PAUC_FROM = 0.80                             # partial area for sensitivity in [0.80, 1]
FN_COSTS = [2, 5, 10, 20, 50, 100]           # cost of a missed murmur, false positive = 1
AUDIO_COSTS = [0, 0.01, 0.02, 0.05, 0.10, 0.25]   # cost per 20 s of recording
PREVALENCE = [0.05, 0.10, 0.20, 0.30]
B = 2000; SEED = 711


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(ok, msg):
    if not ok: raise ValueError(msg)


def load_data(root):
    def latest(folder, file):
        paths = sorted((root / folder).glob('*/Private/' + file)); check(paths, 'Missing ' + folder + ' / ' + file); return paths[-1].parent
    a = latest('01_Audit', 'visits.csv'); f = latest('03_Features', 'features.csv')
    paths = [f / 'Private_folds.csv', f / 'features.csv', f / 'targets.csv', a / 'visits.csv', a / 'audio_index.csv']
    check({p.name: sha(p) for p in paths} == EXPECTED, 'Inputs differ from CirCor 04 to 09 exports')
    folds, x, l, d, w = [pd.read_csv(q) for q in paths]
    keys = ['visit', 'site']
    r = l.merge(folds, on=['visit', 'person', 'fold'], validate='m:1')
    r = r.merge(d[['visit', 'person', 'Campaign', 'Murmur']], on=['visit', 'person', 'Murmur'], validate='m:1')
    r = r.merge(w.loc[w['take'] == 1, keys + ['seconds']], on=keys, validate='1:1')
    v = r.drop_duplicates('visit').sort_values('visit').reset_index(drop=True)
    check(len(v) == 585 and v.Murmur.isin(['Present', 'Absent']).all(), 'Invalid visits')
    r = r.set_index(keys).loc[pd.MultiIndex.from_product([v.visit, S])]
    Y = v.Murmur.eq('Present').to_numpy(int)
    D = r.seconds.to_numpy(float).reshape(-1, 4)
    check(Y.sum() == 120 and np.isfinite(D).all() and (D > 0).all(), 'Labels or durations inconsistent')
    return v, Y, D


def required(y, g): return (int(y.sum()) * g + 99) // 100
def threshold(x, y, g): return np.sort(x[y == 1])[-required(y, g)]


def staged(P, D, order, t, low):
    """Fixed-order stagewise rule. Refer at the first site whose running maximum reaches t;
    clear after stage h (h = 1..3) when the running maximum is below low[h-1]."""
    peaks = np.maximum.accumulate(P[:, order], axis=1)
    stop = peaks >= t
    stop[:, :3] |= peaks[:, :3] < np.array(low)
    stop[:, 3] = True
    k = stop.argmax(1)
    pred = peaks[np.arange(len(P)), k] >= t
    sec = D[:, order].cumsum(1)[np.arange(len(P)), k]
    return pred, sec, k + 1


def tune_fixed(A, y, D, t, g):
    """Lowest training cost rule (FN 10, FP 1, 0.02 per 20 s) over 24 orders and stagewise lower
    thresholds that keeps training sensitivity at the target. Same search space as step 08."""
    need = required(y, g); best = None
    for order in itertools.permutations(range(4)):
        grid = [-np.inf] + list(np.minimum(t, np.quantile(A[:, order[0]], [.15, .35, .55])))
        for low in itertools.combinations_with_replacement(grid, 3):
            p, sec, _ = staged(A, D, list(order), t, low)
            if y @ p < need: continue
            c = (10 * y * ~p + (1 - y) * p + .02 * sec / 20).mean()
            if best is None or (c, sec.mean()) < best[:2]: best = (c, sec.mean(), list(order), low)
    check(best is not None, 'No feasible staged rule')
    return best[2], best[3]


def fit_policies(A, y, Dtr, Bte, Dte, g):
    """Returns policy -> (train_pred, train_sec, test_pred, test_sec, test_sites)."""
    out = {}; pairs = []
    for h in (1, 2, 4):
        for idx in itertools.combinations(range(4), h):
            if h == 4: label = 'All4'
            elif h == 1 and idx != (0,): continue
            elif h == 1: label = 'TV'
            else: label = '_'.join(S[i] for i in idx)
            u = A[:, idx].max(1); t = threshold(u, y, g)
            res = (u >= t, Dtr[:, idx].sum(1), Bte[:, idx].max(1) >= t, Dte[:, idx].sum(1), np.full(len(Bte), h))
            if h == 2: pairs.append((int((1 - y) @ res[0]), res[1].mean(), label, res))
            if label in ('All4', 'TV', 'TV_PV'): out[label] = res
    out['SelectedPair'] = min(pairs, key=lambda z: z[:2])[3]
    t = threshold(A.max(1), y, g)
    order, low = tune_fixed(A, y, Dtr, t, g)
    ptr, str_, _ = staged(A, Dtr, order, t, low)
    pte, ste, nte = staged(Bte, Dte, order, t, low)
    out['FixedStage'] = (ptr, str_, pte, ste, nte)
    return out


def envelope(sens, spec, s_star):
    """Best held-out specificity among operating points with held-out sensitivity >= s_star."""
    ok = sens >= s_star - 1e-12
    return spec[ok].max() if ok.any() else np.nan


_trap = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
GRID = np.linspace(PAUC_FROM, 1, 201)


def pauc(sens, spec, lo=PAUC_FROM, hi=1.0):
    """Area under the upper step envelope of specificity over sensitivity in [lo, hi], scaled to [0, 1].
    hi is the highest held-out sensitivity that every compared policy reaches, so no policy is scored where it has no point."""
    grid = np.linspace(lo, hi, 201)
    ok = sens[None, :] >= grid[:, None] - 1e-12
    vals = np.where(ok, spec[None, :], -np.inf).max(1)
    vals = np.where(np.isfinite(vals), vals, 0.0)
    return _trap(vals, grid) / (hi - lo)


def analyze(v, Y, D, cache):
    old = v.Campaign.eq('CC2014').to_numpy()
    new = v.Campaign.eq('CC2015').to_numpy() & ~v.person.isin(v.person[old]).to_numpy()
    check((old.sum(), Y[old].sum(), new.sum(), Y[new].sum()) == (202, 37, 354, 70), 'Temporal split mismatch')
    jobs = [('Temporal', 0, old, new)] + [('Grouped04', i, v.fold.to_numpy() != i, v.fold.to_numpy() == i) for i in range(1, 6)]
    rows = []; train_rates = []
    for design, k, tr, te in jobs:
        path = cache / f'{design}_{k}_Phase34.npz'
        check(sha(path) == CACHE07[path.name], 'Step 07 cache changed: ' + path.name)
        with np.load(path, allow_pickle=False) as q: A, Bm = q['z'], q['test']
        check(A.shape == (tr.sum(), 4) and Bm.shape == (te.sum(), 4), 'Score shapes')
        y = Y[tr]
        for g in GOALS:
            for pol, (ptr, sectr, pte, secte, nte) in fit_policies(A, y, D[tr], Bm, D[te], g).items():
                rows.append(pd.DataFrame(dict(design=design, fold=k, goal=g, policy=pol, visit=v.visit[te].to_numpy(),
                                              person=v.person[te].to_numpy(), y=Y[te], pred=pte.astype(int), sec=secte, sites=nte)))
                train_rates.append(dict(design=design, fold=k, goal=g, policy=pol,
                                        sens=ptr[y == 1].mean(), spec=1 - ptr[y == 0].mean(),
                                        sec_pos=sectr[y == 1].mean(), sec_neg=sectr[y == 0].mean()))
        print('done', design, k, flush=True)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(train_rates)


def summarize(d, tr_rates):
    out = {}
    pts = d.groupby(['design', 'policy', 'goal']).apply(lambda g: pd.Series(dict(
        sens=g.pred[g.y == 1].mean(), spec=1 - g.pred[g.y == 0].mean(), seconds=g.sec.mean(), sites=g.sites.mean(),
        sec_pos=g.sec[g.y == 1].mean(), sec_neg=g.sec[g.y == 0].mean()))).reset_index()
    out['OperatingPoints'] = pts

    # matched specificity and partial area, with person bootstrap on frozen decisions
    matched = []; contrasts = []
    for design, blk in d.groupby('design'):
        base = blk[(blk.policy == 'All4') & (blk.goal == GOALS[0])].sort_values('visit')
        ids = pd.factorize(base.person)[0]; n = ids.max() + 1; yv = base.y.to_numpy()
        W = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, size=B).astype(float)
        def wsum(x): return W @ np.bincount(ids, weights=np.asarray(x, float), minlength=n)
        pos, neg = wsum(yv), wsum(1 - yv)
        curves = {}
        for pol, g in blk.groupby('policy'):
            S_, P_, SB, PB = [], [], [], []
            for goal, h in g.groupby('goal'):
                h = h.sort_values('visit'); check(np.array_equal(h.visit.to_numpy(), base.visit.to_numpy()), 'Pairing')
                p = h.pred.to_numpy()
                S_.append(p[yv == 1].mean()); P_.append(1 - p[yv == 0].mean())
                SB.append(wsum(yv * p) / pos); PB.append(1 - wsum((1 - yv) * p) / neg)
            curves[pol] = (np.array(S_), np.array(P_), np.array(SB).T, np.array(PB).T)
        hi = min(c[0].max() for k, c in curves.items() if k != 'TV')
        check(hi > PAUC_FROM, 'Policies do not reach the pAUC range')
        stats = {}
        for pol, (s, p, sb, pb) in curves.items():
            row = dict(design=design, policy=pol, pAUC=pauc(s, p, hi=hi), pAUC_range=f'{PAUC_FROM:.2f}-{hi:.3f}')
            boot = {'pAUC': np.array([pauc(sb[b], pb[b], hi=hi) for b in range(B)])}
            for m in MATCH:
                row[f'spec_at_{int(m*100)}'] = envelope(s, p, m)
                boot[f'spec_at_{int(m*100)}'] = np.array([envelope(sb[b], pb[b], m) for b in range(B)])
            for key in list(boot):
                row[key + '_lo'], row[key + '_hi'] = np.nanpercentile(boot[key], [2.5, 97.5])
            matched.append(row); stats[pol] = (row, boot)
        for a, b in [('FixedStage', 'TV_PV'), ('FixedStage', 'All4'), ('TV_PV', 'All4'), ('FixedStage', 'SelectedPair')]:
            for key in ['pAUC'] + [f'spec_at_{int(m*100)}' for m in MATCH]:
                diff = stats[a][1][key] - stats[b][1][key]
                contrasts.append(dict(design=design, method=a, reference=b, metric=key,
                                      difference=stats[a][0][key] - stats[b][0][key],
                                      lower=np.nanpercentile(diff, 2.5), upper=np.nanpercentile(diff, 97.5),
                                      boot_defined=int(np.isfinite(diff).sum())))
    out['Matched'] = pd.DataFrame(matched); out['MatchedContrasts'] = pd.DataFrame(contrasts)

    # decision map: each policy's goal chosen on TRAINING rates for each cost scenario; scored on held-out
    tr = tr_rates.copy(); dm = []
    for cfn, ca, pi in itertools.product(FN_COSTS, AUDIO_COSTS, PREVALENCE):
        def loss(s, sp, sp_, sn): return pi * (1 - s) * cfn + (1 - pi) * (1 - sp) + ca * (pi * sp_ + (1 - pi) * sn) / 20
        tr['L'] = loss(tr.sens, tr.spec, tr.sec_pos, tr.sec_neg)
        pick = tr.loc[tr.groupby(['design', 'fold', 'policy']).L.idxmin(), ['design', 'fold', 'policy', 'goal']]
        sel = d.merge(pick, on=['design', 'fold', 'policy', 'goal'])
        for (design, pol), g in sel.groupby(['design', 'policy']):
            s = g.pred[g.y == 1].mean(); sp = 1 - g.pred[g.y == 0].mean()
            dm.append(dict(design=design, FN_cost=cfn, audio_cost_per_20s=ca, prevalence=pi, policy=pol,
                           sens=s, spec=sp, seconds=g.sec.mean(),
                           loss=loss(s, sp, g.sec[g.y == 1].mean(), g.sec[g.y == 0].mean())))
    dm = pd.DataFrame(dm)
    dm['rank'] = dm.groupby(['design', 'FN_cost', 'audio_cost_per_20s', 'prevalence']).loss.rank(method='min')
    best = dm.loc[dm.groupby(['design', 'FN_cost', 'audio_cost_per_20s', 'prevalence']).loss.idxmin()]
    out['DecisionMap'] = dm; out['Winners'] = best.rename(columns={'policy': 'winner'})
    return out


COL = {'All4': '#4D4D4D', 'TV_PV': '#B5651D', 'SelectedPair': '#D9A05B', 'TV': '#9E9E9E', 'FixedStage': '#1F4E79'}
LAB = {'All4': 'All four sites', 'TV_PV': 'TV+PV', 'SelectedPair': 'Selected pair', 'TV': 'TV only', 'FixedStage': 'Stagewise stopping'}


def figures(T):
    pts = T['OperatingPoints']
    f1, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, design, title in zip(axs, ['Grouped04', 'Temporal'], ['Grouped CV (585 visits)', 'Temporal, 2014 to 2015 (354 visits)']):
        for pol in ['All4', 'TV_PV', 'FixedStage']:
            g = pts[(pts.design == design) & (pts.policy == pol)].sort_values('sens')
            ax.plot(100 * g.sens, 100 * g.spec, 'o-', ms=2.5, lw=1.1, color=COL[pol], label=LAB[pol])
        ax.set_xlim(78, 100.5); ax.set_xlabel('Held-out sensitivity (%)'); ax.set_title(title, loc='left', fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel('Held-out specificity (%)'); axs[0].legend(frameon=False, fontsize=8)
    f1.tight_layout()
    W = T['Winners']; codes = {p: i for i, p in enumerate(POLICIES)}
    f2, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
    cmap = matplotlib.colors.ListedColormap([COL[p] for p in POLICIES])
    for ax, design in zip(axs, ['Grouped04', 'Temporal']):
        g = W[(W.design == design) & (W.prevalence == 0.20)].pivot(index='FN_cost', columns='audio_cost_per_20s', values='winner')
        ax.imshow(g.replace(codes).to_numpy(float), cmap=cmap, vmin=-.5, vmax=len(POLICIES) - .5, aspect='auto', origin='lower')
        ax.set_xticks(range(g.shape[1])); ax.set_xticklabels(g.columns); ax.set_yticks(range(g.shape[0])); ax.set_yticklabels(g.index)
        ax.set_xlabel('Audio cost per 20 s'); ax.set_title(design + ', prevalence 20%', loc='left', fontsize=9)
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                ax.text(j, i, LAB[g.iat[i, j]].replace(' ', '\n', 1), ha='center', va='center', fontsize=5.5, color='white')
    axs[0].set_ylabel('Cost of a missed murmur (FP = 1)')
    f2.tight_layout()
    return f1, f2


def main10(root):
    v, Y, D = load_data(root)
    cache = root / '07_Auto' / 'Private' / 'v1_1.6.1_1.16.3'
    check(cache.is_dir(), 'Missing step 07 cache ' + str(cache))
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1): d, tr = analyze(v, Y, D, cache)
    T = summarize(d, tr)
    f1, f2 = figures(T)
    out = root / '10_Matched' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    (out / 'Private').mkdir(parents=True, exist_ok=False)
    d.to_csv(out / 'Private' / 'Decisions.csv.gz', index=False)
    notes = """Exploratory, after both campaigns had been studied. Frozen step 07 automatic Phase34 margins. No acoustic refit.
Policies: All4, TV_PV, SelectedPair (training-chosen pair), TV, FixedStage (24 orders, stagewise clearance, as step 08).
AdaptiveStage is omitted because steps 06 to 09 found it equal to FixedStage within 1 pp specificity.
Each policy is fitted at training sensitivity targets 70 to 99 percent; held-out operating points come from these rules.
Matched specificity = best held-out specificity among the policy's operating points whose held-out sensitivity is at least 85, 90 or 95 percent.
This envelope uses held-out sensitivity to place points and is descriptive, not a deployable threshold.
pAUC = area under that envelope for sensitivity from 0.80 to the highest held-out sensitivity reached by every policy except TV only (column pAUC_range), scaled to 0 to 1.
Intervals: 2000 person bootstrap draws on frozen decisions, seed 711. No multiplicity adjustment.
Decision map: for each cost and prevalence scenario, every policy's target is chosen on TRAINING rates by expected loss,
then scored on held-out visits with the same loss reweighted to that prevalence. Costs are hypothetical, FP = 1.
Audio excludes handling. No external validation."""
    report = out / 'CirCor_10_Review.zip'
    with zipfile.ZipFile(report, 'w', zipfile.ZIP_DEFLATED) as z:
        for label, t in T.items(): z.writestr(label + '.csv', t.to_csv(index=False))
        z.writestr('Readme.txt', notes); z.writestr('Cache.json', json.dumps(CACHE07, indent=2))
        for name, f in [('Curves.png', f1), ('DecisionMap.png', f2)]:
            b = io.BytesIO(); f.savefig(b, dpi=300, bbox_inches='tight'); z.writestr(name, b.getvalue())
    plt.show()
    pd.set_option('display.width', 200)
    print(T['Matched'].round(3).to_string(index=False))
    print(T['MatchedContrasts'].round(3).to_string(index=False))
    w = T['Winners'].query('prevalence == 0.2').pivot_table(index=['design', 'FN_cost'], columns='audio_cost_per_20s', values='winner', aggfunc='first')
    print(w.to_string())
    print('Saved', report)
    return report


if __name__ == '__main__':
    from google.colab import drive, files
    if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
    report = main10(Path('/content/drive/MyDrive/Healthcare_Research_Bank/CirCor_Adaptive_Study'))
    try: files.download(str(report))
    except Exception as e: print('Use the saved Drive ZIP', e)