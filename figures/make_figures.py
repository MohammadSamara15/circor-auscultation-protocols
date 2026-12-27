"""Reproduce Figures 1 to 4 of the manuscript from the derived result tables in results/.
Run from the repository root:  python figures/make_figures.py
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle, Circle

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "figures"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600,
    "savefig.bbox": "tight", "legend.frameon": False, "axes.titlelocation": "left"})
TITLES = {"Grouped04": "Grouped five-fold CV (585 visits)", "Temporal": "Temporal: 2014 \u2192 2015 (354 visits)"}

def letter(ax, s, dx):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="left")

def figure1(path=None):
    """Study design schematic. Waveform and ROC insets are illustrations, not data."""
    W, Hh = 100, 66
    NAVY, BLUE, RED, GREY = "#1F3A5F", "#2166AC", "#B2182B", "#4D4D4D"
    PH = {"S1": "#4C72B0", "sys": "#DD8452", "S2": "#55A868", "dia": "#C9C9C9"}
    fig = plt.figure(figsize=(7.2, 4.75)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, Hh); ax.axis("off")
    def card(x, y, w, h, num, title, ec=NAVY):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc="white", ec=ec, lw=0.9))
        ax.add_patch(FancyBboxPatch((x, y + h - 5.2), w, 5.2, boxstyle="round,pad=0,rounding_size=1.4", fc=ec, ec=ec, lw=0.9))
        ax.add_patch(Rectangle((x, y + h - 5.2), w, 2, fc=ec, ec=ec, lw=0))
        ax.text(x + 1.6, y + h - 2.6, f"{num}  {title}", color="white", fontsize=8.5, fontweight="bold", va="center")
    def txt(x, y, s): ax.text(x, y, s, fontsize=7.5, va="top", linespacing=1.4)
    def inset(x, y, w, h):
        a = fig.add_axes([x / W, y / Hh, w / W, h / Hh]); a.axis("off"); return a
    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.0, mutation_scale=9))
    card(1, 45, 31, 20, "1", "Data"); card(34.5, 45, 31, 20, "2", "Site score"); card(68, 45, 31, 20, "3", "Visit protocols")
    txt(2.5, 58.3, "CirCor DigiScope v1.0.3\n942 visits; 598 with all\nfour sites; 585 labelled\n556 children\n120 murmur (20.5%)")
    a = inset(21, 46.5, 10, 12)
    a.add_patch(FancyBboxPatch((0.15, 0.05), 0.7, 0.9, boxstyle="round,pad=0,rounding_size=0.25", fc="#F4F1EC", ec="#9A9A9A", lw=0.6))
    for nm, (px, py) in {"AV": (0.36, 0.80), "PV": (0.64, 0.80), "TV": (0.40, 0.44), "MV": (0.66, 0.30)}.items():
        a.add_patch(Circle((px, py), 0.075, fc=RED if nm == "TV" else NAVY, ec="white", lw=0.5))
        a.text(px, py - 0.12, nm, ha="center", va="top", fontsize=6)
    a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect("equal")
    txt(36, 58.3, "Automatic segmentation (MLP + cyclic Viterbi)\n38 phase-spectral inputs \u2192 boosted-tree score")
    for i, (nm, lab) in enumerate([("S1", "S1"), ("sys", "systole"), ("S2", "S2"), ("dia", "diastole")]):
        ax.add_patch(Rectangle((36 + i * 7.2, 52.4), 1.4, 1.1, fc=PH[nm], alpha=0.6, lw=0)); ax.text(37.8 + i * 7.2, 52.95, lab, fontsize=6.5, va="center")
    a = inset(36, 46.2, 28, 5.6)
    t = np.linspace(0, 2, 800); sig = 0.15 * np.random.default_rng(1).standard_normal(t.size)
    for k in range(3):
        for nm, s0, e0 in [("S1", 0, .1), ("sys", .1, .33), ("S2", .33, .42), ("dia", .42, .8)]:
            s, e = k * .8 + s0, k * .8 + e0
            if s > 2: continue
            a.axvspan(s, min(e, 2), color=PH[nm], alpha=0.35, lw=0); m = (t >= s) & (t < e)
            if nm in ("S1", "S2"): sig[m] += np.sin(2 * np.pi * 40 * (t[m] - s)) * np.hanning(m.sum()) * (1.0 if nm == "S1" else 0.8)
            if nm == "sys": sig[m] += 0.35 * np.sin(2 * np.pi * 90 * t[m]) * np.hanning(m.sum())
    a.plot(t, sig, color="black", lw=0.4); a.set_xlim(0, 2)
    for j, sn in enumerate(["AV", "PV", "TV", "MV"]): ax.text(88.5 + j * 2.6, 58.4, sn, fontsize=6, ha="center", va="center")
    for i, (lab, pat) in enumerate([("All four sites", "1111"), ("TV only", "0010"), ("TV+PV", "0110"), ("Selected pair", "pair"), ("Stagewise / adaptive", "stage")]):
        yy = 56.4 - i * 2.3; ax.text(69.5, yy, lab, fontsize=7.5, va="center")
        for j in range(4):
            fc = (NAVY if pat[j] == "1" else "white") if pat[0] in "01" else ("#9DB7D5" if pat == "pair" or j != 2 else NAVY)
            ax.add_patch(Circle((88.5 + j * 2.6, yy), 0.85, fc=fc, ec=NAVY, lw=0.6))
    arrow(32.2, 55, 34.3, 55); arrow(65.7, 55, 67.8, 55)
    card(1, 23, 48.5, 19.5, "4", "Validation designs (children never split)", BLUE)
    ax.text(2.5, 35.4, "Grouped CV, five folds by child", fontsize=7.5, va="center", fontweight="bold")
    for k in range(5):
        for f in range(5): ax.add_patch(Rectangle((4 + f * 5.2, 32.6 - k * 1.45), 5, 1.15, fc=RED if f == k else "#9DB7D5", ec="white", lw=0.4))
    ax.text(31, 30.6, "585 visits, 556 children\n120 positive\nheld-out folds pooled", fontsize=7, va="center")
    ax.text(2.5, 25.6, "Temporal", fontsize=7.5, va="center", fontweight="bold")
    ax.add_patch(Rectangle((13, 24.4), 14, 2.3, fc="#9DB7D5", ec="white")); ax.text(20, 25.55, "2014: train 202 (37+)", fontsize=6.6, ha="center", va="center")
    arrow(27.3, 25.55, 29.4, 25.55)
    ax.add_patch(Rectangle((29.6, 24.4), 18.5, 2.3, fc=RED, ec="white")); ax.text(38.85, 25.55, "2015: test 354 (70+), new children", fontsize=6.6, ha="center", va="center", color="white")
    card(51.5, 23, 47.5, 19.5, "5", "Thresholds learned on training data only", BLUE)
    txt(53, 35.8, "\u2022 Inner three-fold child-grouped out-of-fold scores\n\u2022 Each protocol fitted at training sensitivity targets\n   70% to 99% (30 rules per protocol)\n\u2022 Stagewise order and early-clear limits: lowest\n   training cost over 24 site orders\n\u2022 Rules applied unchanged to held-out visits")
    arrow(83.5, 44.8, 83.5, 42.7); arrow(51.3, 32.7, 49.7, 32.7)
    card(1, 1, 48.5, 19.5, "6a", "Unmatched comparison (usual practice)", RED)
    txt(2.5, 13.8, "Each protocol at its rule for\n90% training sensitivity\nPoints land at different\nheld-out sensitivities\nPaired bootstrap, decisions\nfixed; Holm-adjusted tests")
    card(51.5, 1, 47.5, 19.5, "6b", "Sensitivity-matched comparison", BLUE)
    txt(53, 13.8, "Best held-out specificity at\nsensitivity \u2265 85, 90, 95%\nScaled pAUC, sensitivity\n0.80 to 0.95\nBootstrap re-derives the\nenvelope in every draw")
    fpr = np.linspace(0, 1, 100); roc = lambda fp, k: 1 - (1 - fp) ** k
    for xx, mode in [(28, "u"), (79, "m")]:
        a = fig.add_axes([xx / W, 2.4 / Hh, 17 / W, 12.3 / Hh])
        for k, c, ls in [(5, GREY, "-"), (4.2, BLUE, "--"), (4.6, RED, "-.")]: a.plot(fpr, roc(fpr, k), color=c, lw=1, ls=ls)
        if mode == "u":
            for fp, k, c in [(0.12, 5, GREY), (0.42, 4.2, BLUE), (0.25, 4.6, RED)]: a.plot(fp, roc(fp, k), "o", ms=4.5, color=c, mec="black", mew=0.5)
        else:
            a.axhline(0.9, color="black", lw=0.6, ls=":"); a.text(0.98, 0.84, "sens. 90%", fontsize=5.5, ha="right", va="top")
            for k, c in [(5, GREY), (4.2, BLUE), (4.6, RED)]: a.plot(1 - 0.1 ** (1 / k), 0.9, "o", ms=4.5, color=c, mec="black", mew=0.5)
        a.set_xlim(0, 1); a.set_ylim(0, 1.02); a.set_xticks([]); a.set_yticks([])
        a.set_xlabel("1 \u2212 specificity", fontsize=6, labelpad=1); a.set_ylabel("Sensitivity", fontsize=6, labelpad=1)
        for s in a.spines.values(): s.set_visible(True); s.set_linewidth(0.6)
    arrow(25.25, 22.8, 25.25, 20.7); arrow(75.25, 22.8, 75.25, 20.7)
    fig.savefig(path or OUT / "Figure1_study_design.png", dpi=600); return fig

def figure2():
    p8 = pd.read_csv(RES / "08/Paired.csv"); p11 = pd.read_csv(RES / "11/Paired.csv")
    spec = [("AdaptiveStage", "FixedStage", "Adaptive \u2212 Stagewise"), ("FixedStage", "All4", "Stagewise \u2212 All four"),
            ("TV_PV", "All4", "TV+PV \u2212 All four"), ("TV_PV", "FixedStage", "TV+PV \u2212 Stagewise")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, des, lt in zip(axs, ["Grouped04", "Temporal"], "ab"):
        y = np.arange(len(spec))[::-1]
        un, ma = [], []
        for (m, r, _) in spec:
            u = p8[(p8.design == des) & (p8.target == 90) & (p8.method == m) & (p8.reference == r)].iloc[0]
            un.append((u.spec_pp, u.spec_pp_lo, u.spec_pp_hi))
            q = p11[(p11.design == des) & (p11.metric == "spec_min_90")]
            h = q[(q.method == m) & (q.reference == r)]
            if len(h): h = h.iloc[0]; ma.append((100 * h.estimate, 100 * h.lower, 100 * h.upper))
            else: h = q[(q.method == r) & (q.reference == m)].iloc[0]; ma.append((-100 * h.estimate, -100 * h.upper, -100 * h.lower))
        un, ma = np.array(un), np.array(ma)
        ax.axvline(0, color="#6B6B6B", lw=0.8, zorder=0)
        ax.errorbar(un[:, 0], y + .15, xerr=[un[:, 0] - un[:, 1], un[:, 2] - un[:, 0]], fmt="o", color="#B2182B", ms=5, capsize=2, lw=1.2, label="Transferred training threshold (target 90%)")
        ax.errorbar(ma[:, 0], y - .15, xerr=[ma[:, 0] - ma[:, 1], ma[:, 2] - ma[:, 0]], fmt="s", mfc="white", color="#2166AC", ms=5, capsize=2, lw=1.2, label="Matched held-out sensitivity \u2265 90%")
        ax.set_yticks(y); ax.set_yticklabels([s[2] for s in spec]); ax.set_xlim(-58, 58)
        ax.set_xlabel("Difference in specificity (percentage points)"); ax.set_title(TITLES[des])
        letter(ax, lt, -0.52 if lt == "a" else -0.08)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0))
    fig.subplots_adjust(bottom=0.25, wspace=0.08); fig.savefig(OUT / "Figure2_unmatched_vs_matched.png"); plt.close(fig)

def figure3():
    op = pd.read_csv(RES / "10/OperatingPoints.csv")
    pol = [("All4", "All four sites", "#4D4D4D", "o", "-"), ("TV_PV", "TV+PV (fixed pair)", "#2166AC", "s", "--"), ("FixedStage", "Stagewise (fixed order)", "#B2182B", "^", "-.")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for ax, des, lt in zip(axs, ["Grouped04", "Temporal"], "ab"):
        for p, lab, c, mk, ls in pol:
            d = op[(op.design == des) & (op.policy == p)].sort_values("goal")
            ax.plot(1 - d.spec, d.sens, ls=ls, color=c, lw=1.2, marker=mk, ms=3, mfc="white", label=lab)
            g = d[d.goal == 90].iloc[0]; ax.plot(1 - g.spec, g.sens, marker=mk, ms=8, color=c, mec="black", mew=0.7, zorder=3)
        ax.axhline(0.90, color="#6B6B6B", lw=0.7, ls=":", zorder=0)
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(0.69, 1.015); ax.set_xlabel("1 \u2212 specificity (held-out)"); ax.set_title(TITLES[des])
        letter(ax, lt, -0.17 if lt == "a" else -0.08)
    axs[0].set_ylabel("Sensitivity (held-out)")
    h, l = axs[0].get_legend_handles_labels()
    h.append(Line2D([], [], marker="o", ls="", ms=8, mfc="#BBBBBB", mec="black", mew=0.7)); l.append("Rule fitted for 90% training sensitivity")
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01)); fig.subplots_adjust(bottom=0.30, wspace=0.06)
    fig.savefig(OUT / "Figure3_operating_curves.png"); plt.close(fig)

def figure4():
    s = pd.read_csv(RES / "12/Summary.csv"); x = np.arange(3); w = 0.36
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for k, des in enumerate(["Grouped04", "Temporal"]):
        d = s[s.design == des].sort_values("constraint"); xs = x + (k - 0.5) * w
        kw = dict(fc="#4D4D4D", ec="white") if des == "Grouped04" else dict(fc="white", ec="#2166AC", hatch="//")
        axs[0].bar(xs, d.met, w, **kw)
        for xi, v in zip(xs, d.met): axs[0].text(xi, v + 3, f"{v}", ha="center", va="bottom", fontsize=7)
        axs[1].bar(xs, d.mean_relative_pct, w, **kw)
        axs[1].plot(xs, d.median_relative_pct, ls="", marker="D", ms=4, color="#B2182B", zorder=3)
    for a in axs: a.set_xticks(x); a.set_xticklabels(["\u2265 85%", "\u2265 90%", "\u2265 95%"]); a.set_xlabel("Held-out sensitivity floor")
    axs[0].set_ylabel("Scenarios meeting the floor (of 144)"); axs[0].set_ylim(0, 165); axs[0].axhline(144, color="#6B6B6B", lw=0.7, ls=":")
    axs[1].set_ylabel("Mean relative regret, %"); axs[1].set_ylim(0, 50)
    axs[0].set_title("Training-chosen rule reaches the floor"); axs[1].set_title("Excess loss over best feasible protocol")
    h = [Patch(fc="#4D4D4D", ec="white", label="Grouped CV"), Patch(fc="white", ec="#2166AC", hatch="//", label="Temporal"),
         Line2D([], [], ls="", marker="D", ms=4, color="#B2182B", label="Median relative regret")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0))
    letter(axs[0], "a", -0.2); letter(axs[1], "b", -0.16); fig.subplots_adjust(wspace=0.32, bottom=0.27)
    fig.savefig(OUT / "Figure4_selection_regret.png"); plt.close(fig)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (figure1, figure2, figure3, figure4): f(); plt.close("all")
    print("Figures written to", OUT)
