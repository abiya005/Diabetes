"""Publication figures from the results directory. Usage: python -m dfr.figures <results> <outdir>"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import AGE_GROUPS
from .models import LEARNED

# Validated categorical palette (fixed order), plus markers/linestyles so identity is never colour-only.
COLOR = dict(zip(LEARNED, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
MARK = dict(zip(LEARNED, ["o", "s", "^", "D"]))
LINE = dict(zip(LEARNED, ["-", "--", "-.", ":"]))
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "lines.linewidth": 1.6, "lines.markersize": 5})


def msd(df, by, col):
    g = df.groupby(by)[col]
    return g.mean().rename("mean").to_frame().join(g.std().rename("sd"))


def legend_below(fig, ax, n=4):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=n, bbox_to_anchor=(0.5, -0.04))


def fig_operating_points(R, out):
    """ROC curves (seed 0) with the default-0.5 and validation sens-0.80 operating points marked."""
    cur = pd.read_csv(f"{R}/seed0_curves.csv"); ov = pd.read_csv(f"{R}/overall.csv")
    ov = ov[(ov.seed == 0) & (ov["eval"] == "2015 test")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    for m in LEARNED:
        c = cur[(cur.model == m) & (cur.kind == "roc")]
        ax.plot(c.x, c.y, color=COLOR[m], ls=LINE[m], lw=1.3, label=m)
        for rule, face in [("default", "white"), ("sens80", COLOR[m])]:
            r = ov[(ov.model == m) & (ov.rule == rule)].iloc[0]
            ax.plot(r.FPR, r.Recall, marker=MARK[m], ms=7, mfc=face, mec=COLOR[m], mew=1.4, ls="none",
                    zorder=5)
    ax.plot([0, 1], [0, 1], color=AXIS, lw=0.8)
    ax.set(xlabel="False-positive rate", ylabel="Recall (sensitivity)", xlim=(0, 1), ylim=(0, 1),
           title="(a) One curve, different operating points")
    ax.text(0.40, 0.08, "hollow = default 0.5 cut-off\nfilled = validation recall 0.80", color=INK2, fontsize=7.5)
    # (b) recall and accuracy by rule, mean +/- SD over seeds
    ax = axes[1]; full = pd.read_csv(f"{R}/overall.csv"); full = full[full["eval"] == "2015 test"]
    x = np.arange(len(LEARNED)); w = 0.36
    for i, (rule, lab, hatch) in enumerate([("default", "Default 0.5", "////"), ("sens80", "Validation recall 0.80", None)]):
        s = msd(full[full.rule == rule], "model", "Recall").reindex(LEARNED)
        ax.bar(x + (i - 0.5) * w, s["mean"] * 100, w * 0.92, yerr=s["sd"] * 100,
               color=[COLOR[m] for m in LEARNED], alpha=1 if hatch is None else 0.35, hatch=hatch,
               edgecolor=[COLOR[m] for m in LEARNED], linewidth=0.8, label=lab, error_kw={"lw": 0.8})
    ax.set_xticks(x, [m.replace(" ", "\n", 1) for m in LEARNED]); ax.set_ylim(0, 100)
    ax.set(ylabel="Recall on test set (%)", title="(b) Recall by threshold rule (10 seeds)")
    ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout(); fig.savefig(f"{out}/fig2_operating_points.pdf"); plt.close(fig)


def fig_subgroups(R, out):
    """Subgroup AUC (discrimination) vs subgroup FNR (misses) by age, mean +/- SD across seeds."""
    g = pd.read_csv(f"{R}/groups.csv")
    g = g[(g["eval"] == "2015 test") & (g.rule == "sens80") & (g.attr == "age") & g.model.isin(LEARNED)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    x = np.arange(len(AGE_GROUPS)); off = np.linspace(-0.18, 0.18, len(LEARNED))
    for ax, col, lab, scale in [(axes[0], "AUC", "AUC within group", 1), (axes[1], "FNR", "False-negative rate (%)", 100),
                                (axes[2], "FPR", "False-positive rate (%)", 100)]:
        for k, m in enumerate(LEARNED):
            s = msd(g[g.model == m], "group", col).reindex(AGE_GROUPS)
            ax.errorbar(x + off[k], s["mean"] * scale, yerr=s["sd"] * scale, color=COLOR[m], marker=MARK[m],
                        ls=LINE[m], lw=1.1, ms=4.5, capsize=0, label=m)
        ax.set_xticks(x, AGE_GROUPS); ax.set(xlabel="Age group", ylabel=lab)
    axes[0].set_title("(a) Discrimination"); axes[1].set_title("(b) Missed cases"); axes[2].set_title("(c) False alarms")
    legend_below(fig, axes[0]); fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(f"{out}/fig3_subgroups.pdf"); plt.close(fig)


def fig_robustness(R, out):
    """Row 1: overall AUC drop per perturbation. Row 2: change in FNR for 18-34 vs 65+ (all models)."""
    rb = pd.read_csv(f"{R}/robust.csv")
    perts = ["MCAR", "MNAR", "Corruption"]
    base = rb[rb.level == 0].set_index(["seed", "model", "pert", "scope"])
    rb = rb.join(base[["AUC", "FNR"]], on=["seed", "model", "pert", "scope"], rsuffix="_0")
    rb["dAUC"] = rb.AUC_0 - rb.AUC; rb["dFNR"] = (rb.FNR - rb.FNR_0) * 100
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9), sharex=True)
    lv = sorted(rb.level.unique())
    for j, pert in enumerate(perts):
        ax = axes[0, j]; d = rb[(rb.pert == pert) & (rb.scope == "Overall")]
        for m in LEARNED:
            s = msd(d[d.model == m], "level", "dAUC").reindex(lv)
            ax.plot(np.array(lv) * 100, s["mean"], color=COLOR[m], marker=MARK[m], ls=LINE[m], label=m)
            ax.fill_between(np.array(lv) * 100, s["mean"] - s["sd"], s["mean"] + s["sd"], color=COLOR[m], alpha=0.12, lw=0)
        ax.set_title(f"{pert}"); ax.set_ylabel("AUC loss" if j == 0 else "")
        ax = axes[1, j]
        for scope, mk in [("18-34", "o"), ("65+", "s")]:
            d = rb[(rb.pert == pert) & (rb.scope == scope)]
            for m in LEARNED:
                s = msd(d[d.model == m], "level", "dFNR").reindex(lv)
                ax.plot(np.array(lv) * 100, s["mean"], color=COLOR[m], marker=mk, ls="-" if scope == "18-34" else ":",
                        lw=1.1, ms=4, mfc="white" if scope == "65+" else COLOR[m])
        ax.axhline(0, color=AXIS, lw=0.8); ax.set_xlabel("Perturbation rate (%)")
        ax.set_ylabel("Change in FNR (pp)" if j == 0 else "")
    for ax in axes.ravel():
        ax.set_xticks([0, 5, 10, 20])
    axes[1, 0].text(0.02, 0.95, "filled circles, solid = 18-34\nhollow squares, dotted = 65+", transform=axes[1, 0].transAxes,
                    va="top", fontsize=7, color=INK2)
    legend_below(fig, axes[0, 0]); fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(f"{out}/fig4_robustness.pdf"); plt.close(fig)


def fig_calibration(R, out):
    cur = pd.read_csv(f"{R}/seed0_curves.csv"); cur = cur[cur.kind == "calibration"]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2), sharey=True)
    for ax, a in zip(axes, AGE_GROUPS):
        for m in LEARNED:
            c = cur[(cur.model == m) & (cur.group == a)]
            ax.plot(c.x, c.y, color=COLOR[m], marker=MARK[m], ls=LINE[m], lw=1.1, ms=3.5, label=m)
        ax.plot([0, 1], [0, 1], color=AXIS, lw=0.8); ax.set(xlim=(0, 1), ylim=(0, 1), title=f"Age {a}",
                                                               xlabel="Mean predicted risk")
    axes[0].set_ylabel("Observed prevalence"); legend_below(fig, axes[0]); fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{out}/fig5_calibration.pdf"); plt.close(fig)


def fig_mitigation(R, out):
    mt = pd.read_csv(f"{R}/mitigation.csv"); mt = mt[mt.scope.isin(AGE_GROUPS)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    x = np.arange(len(AGE_GROUPS)); w = 0.2
    for ax, col, lab in [(axes[0], "Recall", "Recall (%)"), (axes[1], "FPR", "False-positive rate (%)")]:
        for k, m in enumerate(LEARNED):
            for strat, alpha, hatch in [("Global", 0.35, "////"), ("Age-specific", 1.0, None)]:
                s = msd(mt[(mt.model == m) & (mt.strategy == strat)], "scope", col).reindex(AGE_GROUPS)
                pos = x + (k - 1.5) * w
                if strat == "Global":
                    ax.bar(pos, s["mean"] * 100, w * 0.9, color=COLOR[m], alpha=alpha, hatch=hatch, edgecolor=COLOR[m], lw=0.6)
                else:
                    ax.plot(pos, s["mean"] * 100, marker=MARK[m], ls="none", color=INK, mfc=COLOR[m], ms=5, label=m)
        ax.set_xticks(x, AGE_GROUPS); ax.set(xlabel="Age group", ylabel=lab)
    axes[0].set_title("(a) Recall: bars global, markers age-specific"); axes[1].set_title("(b) Cost in false positives")
    legend_below(fig, axes[0]); fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{out}/fig6_mitigation.pdf"); plt.close(fig)


def main(R, out):
    os.makedirs(out, exist_ok=True)
    for f in (fig_operating_points, fig_subgroups, fig_robustness, fig_calibration, fig_mitigation):
        f(R, out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
