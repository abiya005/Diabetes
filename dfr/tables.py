"""LaTeX tables + a macro file of every number quoted in the manuscript text.
Usage: python -m dfr.tables <results> <outdir>"""
import json, os, re, sys
import numpy as np
import pandas as pd
from scipy import stats

from .data import AGE_GROUPS
from .evaluation import holm
from .models import LEARNED, SEARCH

BASELINES = ["ADA-adapted score", "Age+Sex only"]
ALL = LEARNED + BASELINES
SHORT = {"Logistic Regression": "LR", "Random Forest": "RF", "Linear SVM": "SVM", "XGBoost": "XGB",
         "ADA-adapted score": "ADA", "Age+Sex only": "Demo"}
MACROS = {}
AK = {"18-34": "Young", "35-49": "Mid", "50-64": "Late", "65+": "Senior"}   # age keys for macro names


def mac(name, value):
    """Register a macro; names are letters only (LaTeX)."""
    clean = re.sub(r"[^A-Za-z]", "", name)
    if clean in MACROS and MACROS[clean] != value:
        raise KeyError(f"macro collision: {name} -> {clean}")
    MACROS[clean] = value
    return value


def pm(s, scale=1, d=3):
    return f"{s.mean() * scale:.{d}f} $\\pm$ {s.std() * scale:.{d}f}"


def f(x, d=3):
    out = f"{x:.{d}f}"
    return out[1:] if out.startswith("-") and float(out) == 0 else out   # no "-0.000"


def pval(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def write(out, name, body):
    open(f"{out}/{name}.tex", "w").write(body)


def tab_cohort(R, out):
    c = json.load(open(f"{R}/cohort.json"))
    mac("NRaw", f"{c['n_2015_raw']:,}"); mac("NDedup", f"{c['n_2015_dedup']:,}")
    mac("NDup", f"{c['n_2015_raw'] - c['n_2015_dedup']:,}")
    mac("PctDup", f"{(1 - c['n_2015_dedup'] / c['n_2015_raw']) * 100:.2f}")
    mac("NTwentyOne", f"{c['n_2021_dedup']:,}")
    mac("PrevFifteen", f"{c['prev_2015'] * 100:.2f}"); mac("PrevTwentyOne", f"{c['prev_2021'] * 100:.2f}")
    rows = []
    for a in AGE_GROUPS:
        n15, p15 = c["age_2015"]["size"][a], c["age_2015"]["mean"][a]
        n21, p21 = c["age_2021"]["size"][a], c["age_2021"]["mean"][a]
        mac(f"Prev{AK[a]}", f"{p15 * 100:.1f}")
        rows.append(f"{a} & {n15:,} ({n15 / c['n_2015_dedup'] * 100:.1f}) & {p15 * 100:.1f} & "
                    f"{n21:,} ({n21 / c['n_2021_dedup'] * 100:.1f}) & {p21 * 100:.1f} \\\\")
    for s in ["Female", "Male"]:
        n15, p15 = c["sex_2015"]["size"][s], c["sex_2015"]["mean"][s]
        rows.append(f"{s} & {n15:,} ({n15 / c['n_2015_dedup'] * 100:.1f}) & {p15 * 100:.1f} & -- & -- \\\\")
    write(out, "tab_cohort", "\n".join([
        "\\begin{tabular}{@{}lrrrr@{}}\\toprule",
        "& \\multicolumn{2}{c}{BRFSS 2015 (development)} & \\multicolumn{2}{c}{BRFSS 2021 (temporal)}\\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Group & $n$ (\\%) & Positive (\\%) & $n$ (\\%) & Positive (\\%)\\\\\\midrule",
        f"All & {c['n_2015_dedup']:,} (100) & {c['prev_2015'] * 100:.1f} & {c['n_2021_dedup']:,} (100) & {c['prev_2021'] * 100:.1f}\\\\",
        *rows, "\\bottomrule\\end{tabular}"]))


def tab_tuning(R, out):
    t = json.load(open(f"{R}/tuning.json")); rows = []
    for m in LEARNED:
        space = "; ".join(f"{k.split('__')[-1]}: {len(v)} values" if len(v) > 6 else
                          f"{k.split('__')[-1]}: \\{{{', '.join(str(x) for x in v)}\\}}"
                          for k, v in SEARCH[m].items())
        best = ", ".join(f"{k.split('__')[-1]}={float(v):.3g}" if isinstance(v, (int, float)) or re.match(r'^[\d.e-]+$', str(v))
                         else f"{k.split('__')[-1]}={v}" for k, v in t[m]["params"].items())
        rows.append(f"{m} & {space.replace('_', ' ')} & {best.replace('_', ' ')} & {t[m]['cv_auc']:.3f} & {t[m]['tune_s']:.0f}\\\\")
    write(out, "tab_tuning", "\n".join([
        "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{2.2cm}>{\\raggedright\\arraybackslash}p{5.3cm}>{\\raggedright\\arraybackslash}p{4.2cm}rr@{}}\\toprule",
        "Model & Search space & Selected & CV AUC & Time (s)\\\\\\midrule", *rows, "\\bottomrule\\end{tabular}"]))


def tab_main(R, out):
    ov = pd.read_csv(f"{R}/overall.csv"); ov = ov[ov["eval"] == "2015 test"]
    rows = []
    for m in ALL:
        d = ov[(ov.model == m) & (ov.rule == "sens80")]; dd = ov[(ov.model == m) & (ov.rule == "default")]
        brier = pm(d.Brier) if m in LEARNED else "--"
        rows.append(f"{m} & {pm(d.AUC)} & {pm(d.AUPRC)} & {pm(d.Recall, 100, 1)} & {pm(d.Specificity, 100, 1)} & "
                    f"{pm(d.Precision, 100, 1)} & {pm(d.Accuracy, 100, 1)} & {brier} & {pm(dd.Recall, 100, 1)} & {pm(dd.Accuracy, 100, 1)}\\\\")
        if m == LEARNED[-1]:
            rows.append("\\midrule")
        s = SHORT[m]
        for k, col, sc, dg in [("AUC", "AUC", 1, 3), ("AUPRC", "AUPRC", 1, 3), ("Rec", "Recall", 100, 1),
                               ("Spec", "Specificity", 100, 1), ("Acc", "Accuracy", 100, 1), ("Prec", "Precision", 100, 1)]:
            mac(f"{k}{s}", f"{d[col].mean() * sc:.{dg}f}"); mac(f"{k}{s}SD", f"{d[col].std() * sc:.{dg}f}")
            mac(f"{k}{s}Default", f"{dd[col].mean() * sc:.{dg}f}")
        if m in LEARNED:
            mac(f"Brier{s}", f(d.Brier.mean())); mac(f"CalLarge{s}", f(d.CalInLarge.mean()))
    majority = 1 - ov.prevalence.mean(); mac("AccMajority", f"{majority * 100:.2f}")
    a = ov[(ov.rule == "sens80") & ov.model.isin(LEARNED)].groupby("model").AUC.mean()
    mac("AUCrangeLo", f"{a.min():.3f}"); mac("AUCrangeHi", f"{a.max():.3f}"); mac("AUCspread", f"{a.max() - a.min():.3f}")
    r = ov[(ov.rule == "default") & ov.model.isin(LEARNED)].groupby("model").Recall.mean() * 100
    mac("RecDefaultLo", f"{r.min():.1f}"); mac("RecDefaultHi", f"{r.max():.1f}")
    r8 = ov[(ov.rule == "sens80") & ov.model.isin(LEARNED)].groupby("model").Recall.mean() * 100
    mac("RecEightyLo", f"{r8.min():.1f}"); mac("RecEightyHi", f"{r8.max():.1f}")
    th = ov[(ov.rule == "sens80") & ov.model.isin(LEARNED)].groupby("model").threshold.mean()
    for m in LEARNED:
        mac(f"Thr{SHORT[m]}", f"{th[m]:.3f}")
    write(out, "tab_main", "\n".join([
        "\\begin{tabular}{@{}lccccccc|cc@{}}\\toprule",
        "& \\multicolumn{7}{c|}{Validation-selected threshold (recall 0.80)} & \\multicolumn{2}{c}{Default threshold$^{a}$}\\\\",
        "Model & AUC & AUPRC & Recall (\\%) & Spec.\\ (\\%) & PPV (\\%) & Acc.\\ (\\%) & Brier & Recall (\\%) & Acc.\\ (\\%)\\\\\\midrule",
        *rows, "\\bottomrule\\end{tabular}"]))


def tab_delong(R, out):
    d = pd.read_csv(f"{R}/seed0_delong.csv"); rows = []
    for _, r in d.iterrows():
        rows.append(f"{r.model_1} vs {r.model_2} & {r['diff']:+.4f} & {r.z:.2f} & {pval(r.p)} & {pval(r.p_holm)}\\\\")
    sig = (d.p_holm < 0.05).sum(); mac("DeLongSig", str(sig)); mac("DeLongTotal", str(len(d)))
    write(out, "tab_delong", "\n".join(["\\begin{tabular}{@{}lrrrr@{}}\\toprule",
                                        "Comparison & $\\Delta$AUC & $z$ & $p$ & $p_{\\text{Holm}}$\\\\\\midrule",
                                        *rows, "\\bottomrule\\end{tabular}"]))
    b = pd.read_csv(f"{R}/seed0_bootstrap.csv").set_index("model")
    for m in ALL:
        s = SHORT[m]
        mac(f"AUCCI{s}", f"{b.loc[m, 'AUC_lo']:.3f}--{b.loc[m, 'AUC_hi']:.3f}")
        mac(f"EODCI{s}", f"{b.loc[m, 'EODage_lo']:.3f}--{b.loc[m, 'EODage_hi']:.3f}")


def tab_fairness(R, out):
    g = pd.read_csv(f"{R}/groups.csv"); g = g[(g["eval"] == "2015 test") & (g.rule == "sens80")]
    gp = pd.read_csv(f"{R}/gaps.csv"); gp = gp[(gp["eval"] == "2015 test") & (gp.rule == "sens80")]
    perm = pd.read_csv(f"{R}/seed0_permutation.csv")
    rows = []
    for m in LEARNED:
        s = SHORT[m]
        for i, a in enumerate(AGE_GROUPS):
            d = g[(g.model == m) & (g.attr == "age") & (g.group == a)]
            lead = f"\\multirow{{4}}{{*}}{{{m}}}" if i == 0 else ""
            rows.append(f"{lead} & {a} & {pm(d.AUC)} & {pm(d.FNR, 100, 1)} & {pm(d.FPR, 100, 1)} & {pm(d.SelectionRate, 100, 1)} & {pm(d.Brier)} & {d.CalInLarge.mean():+.3f}\\\\")
            a_ = AK[a]
            mac(f"AUC{s}{a_}", f"{d.AUC.mean():.3f}"); mac(f"FNR{s}{a_}", f"{d.FNR.mean() * 100:.1f}")
            mac(f"FPR{s}{a_}", f"{d.FPR.mean() * 100:.1f}"); mac(f"Cal{s}{a_}", f"{d.CalInLarge.mean():+.3f}")
        q = gp[(gp.model == m) & (gp.attr == "age")]; qs = gp[(gp.model == m) & (gp.attr == "sex")]
        pe = perm[(perm.model == m)].set_index(["attr", "stat"])
        rows.append(f" & \\textit{{Age gap}} & {pm(q.AUCgap)} & {pm(q.EOD, 100, 1)} & {pm(q.FPRgap, 100, 1)} & {pm(q.DPD, 100, 1)} & & \\\\")
        rows.append(f" & \\textit{{Sex gap}} & {pm(qs.AUCgap)} & {pm(qs.EOD, 100, 1)} & {pm(qs.FPRgap, 100, 1)} & {pm(qs.DPD, 100, 1)} & & \\\\\\midrule")
        mac(f"EODAge{s}", f"{q.EOD.mean():.3f}"); mac(f"EODSex{s}", f"{qs.EOD.mean():.3f}")
        mac(f"AUCGapAge{s}", f"{q.AUCgap.mean():.3f}"); mac(f"AUCGapSex{s}", f"{qs.AUCgap.mean():.3f}")
        for attr in ["age", "sex"]:
            for stat in ["EOD", "AUCgap"]:
                mac(f"P{stat}{attr}{s}", pval(pe.loc[(attr, stat), "p_holm"]))
    eods = gp[(gp.attr == "age") & gp.model.isin(LEARNED)].groupby("model").EOD.mean()
    eodsx = gp[(gp.attr == "sex") & gp.model.isin(LEARNED)].groupby("model").EOD.mean()
    mac("EODAgeLo", f"{eods.min():.3f}"); mac("EODAgeHi", f"{eods.max():.3f}")
    mac("EODSexHi", f"{eodsx.max():.3f}"); mac("EODSexLo", f"{eodsx.min():.3f}")
    fn = g[(g.attr == "age") & (g.group == "18-34") & g.model.isin(LEARNED)].groupby("model").FNR.mean() * 100
    mac("FNRYoungLo", f"{fn.min():.1f}"); mac("FNRYoungHi", f"{fn.max():.1f}")
    fo = g[(g.attr == "age") & (g.group == "65+") & g.model.isin(LEARNED)].groupby("model").FNR.mean() * 100
    mac("FNROldLo", f"{fo.min():.1f}"); mac("FNROldHi", f"{fo.max():.1f}")
    fpo = g[(g.attr == "age") & (g.group == "65+") & g.model.isin(LEARNED)].groupby("model").FPR.mean() * 100
    mac("FPROldLo", f"{fpo.min():.1f}"); mac("FPROldHi", f"{fpo.max():.1f}")
    ay = g[(g.attr == "age") & (g.group == "18-34") & g.model.isin(LEARNED)].groupby("model").AUC.mean()
    ao = g[(g.attr == "age") & (g.group == "65+") & g.model.isin(LEARNED)].groupby("model").AUC.mean()
    mac("AUCYoungLo", f"{ay.min():.3f}"); mac("AUCYoungHi", f"{ay.max():.3f}")
    mac("AUCOldLo", f"{ao.min():.3f}"); mac("AUCOldHi", f"{ao.max():.3f}")
    write(out, "tab_fairness", "\n".join([
        "\\begin{tabular}{@{}llcccccc@{}}\\toprule",
        "Model & Group & AUC & FNR (\\%) & FPR (\\%) & Flagged (\\%) & Brier & Mean pred.\\ $-$ obs.\\\\\\midrule",
        *rows[:-1], rows[-1].replace("\\\\\\midrule", "\\\\"), "\\bottomrule\\end{tabular}"]))


def tab_robust(R, out):
    rb = pd.read_csv(f"{R}/robust.csv")
    base = rb[rb.level == 0].set_index(["seed", "model", "pert", "scope"])
    rb = rb.join(base[["AUC", "FNR"]], on=["seed", "model", "pert", "scope"], rsuffix="_0")
    rb["dAUC"] = rb.AUC_0 - rb.AUC; rb["dFNR"] = (rb.FNR - rb.FNR_0) * 100
    rows, tests = [], []
    top = rb[rb.level == 0.2]
    for m in LEARNED:
        cells = []
        for pert in ["MCAR", "MNAR", "Corruption"]:
            o = top[(top.model == m) & (top.pert == pert) & (top.scope == "Overall")].sort_values("seed")
            y = top[(top.model == m) & (top.pert == pert) & (top.scope == "18-34")].sort_values("seed")
            ol = top[(top.model == m) & (top.pert == pert) & (top.scope == "65+")].sort_values("seed")
            p_auc = stats.wilcoxon(o.dAUC, alternative="greater").pvalue
            p_gap = stats.wilcoxon(y.dFNR.values - ol.dFNR.values).pvalue
            tests += [("auc", m, pert, p_auc), ("gap", m, pert, p_gap)]
            cells.append((pm(o.dAUC), pm(y.dFNR, 1, 1), pm(ol.dFNR, 1, 1)))
            s = SHORT[m]
            mac(f"dAUC{s}{pert}", f"{o.dAUC.mean():.3f}"); mac(f"dFNRYoung{s}{pert}", f"{y.dFNR.mean():.1f}")
            mac(f"dFNROld{s}{pert}", f"{ol.dFNR.mean():.1f}")
        rows.append((m, cells))
    tp = pd.DataFrame(tests, columns=["kind", "model", "pert", "p"])
    tp["p_holm"] = np.nan
    for k in ["auc", "gap"]:
        idx = tp.kind == k; tp.loc[idx, "p_holm"] = holm(tp.loc[idx, "p"])
    tp.to_csv(f"{R}/robust_tests.csv", index=False)
    mac("RobAUCMaxP", pval(tp[tp.kind == "auc"].p_holm.max()))
    lines = []
    for m, cells in rows:
        ps = [tp[(tp.kind == "gap") & (tp.model == m) & (tp.pert == p)].p_holm.iloc[0] for p in ["MCAR", "MNAR", "Corruption"]]
        lines.append(f"{m} & " + " & ".join(f"{c[0]} & {c[1]} & {c[2]} & {pval(p)}" for c, p in zip(cells, ps)) + "\\\\")
    for pert in ["MCAR", "MNAR", "Corruption"]:
        o = top[(top.pert == pert) & (top.scope == "Overall")].groupby("model").dAUC.mean()
        mac(f"dAUC{pert}Lo", f"{o.min():.3f}"); mac(f"dAUC{pert}Hi", f"{o.max():.3f}")
        mac(f"MostRobust{pert}", o.idxmin()); mac(f"LeastRobust{pert}", o.idxmax())
    write(out, "tab_robust", "\n".join([
        "\\begin{tabular}{@{}l" + "cccc" * 3 + "@{}}\\toprule",
        "& \\multicolumn{4}{c}{MCAR 20\\%} & \\multicolumn{4}{c}{MNAR 20\\%} & \\multicolumn{4}{c}{Corruption 20\\%}\\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}",
        "Model" + " & $\\Delta$AUC & $\\Delta$FNR$_{18\\text{--}34}$ & $\\Delta$FNR$_{65+}$ & $p$" * 3 + "\\\\\\midrule",
        *lines, "\\bottomrule\\end{tabular}"]))


def tab_temporal(R, out):
    ov = pd.read_csv(f"{R}/overall.csv"); g = pd.read_csv(f"{R}/groups.csv")
    rows, drops = [], {}
    for m in ALL:
        a = ov[(ov.model == m) & (ov.rule == "sens80") & (ov["eval"] == "2015 test")].sort_values("seed")
        b = ov[(ov.model == m) & (ov.rule == "sens80") & (ov["eval"] == "2021 temporal")].sort_values("seed")
        drops[m] = a.AUC.values - b.AUC.values
        gy = g[(g.model == m) & (g.rule == "sens80") & (g["eval"] == "2021 temporal") & (g.group == "18-34")]
        go = g[(g.model == m) & (g.rule == "sens80") & (g["eval"] == "2021 temporal") & (g.group == "65+")]
        cal = f"{b.CalInLarge.mean():+.3f}" if m in LEARNED else "--"
        rows.append(f"{m} & {pm(b.AUC)} & {pm(pd.Series(drops[m]))} & {pm(b.Recall, 100, 1)} & {pm(b.FPR, 100, 1)} & "
                    f"{pm(gy.FNR, 100, 1)} & {pm(go.FNR, 100, 1)} & {cal}\\\\")
        s = SHORT[m]
        mac(f"TAUC{s}", f"{b.AUC.mean():.3f}"); mac(f"TRec{s}", f"{b.Recall.mean() * 100:.1f}")
        mac(f"TdAUC{s}", f"{drops[m].mean():.3f}"); mac(f"TFNRYoung{s}", f"{gy.FNR.mean() * 100:.1f}")
        mac(f"TFNROld{s}", f"{go.FNR.mean() * 100:.1f}")
        if m == LEARNED[-1]:
            rows.append("\\midrule")
    fr = stats.friedmanchisquare(*[drops[m] for m in LEARNED])
    mac("FriedmanChi", f"{fr.statistic:.2f}"); mac("FriedmanP", pval(fr.pvalue))
    td = ov[(ov.rule == "sens80") & (ov["eval"] == "2021 temporal") & ov.model.isin(LEARNED)].groupby("model").Recall.mean() * 100
    mac("TRecLo", f"{td.min():.1f}"); mac("TRecHi", f"{td.max():.1f}")
    dd = {m: drops[m].mean() for m in LEARNED}
    mac("TdAUCLo", f"{min(dd.values()):.3f}"); mac("TdAUCHi", f"{max(dd.values()):.3f}")
    write(out, "tab_temporal", "\n".join([
        "\\begin{tabular}{@{}lccccccc@{}}\\toprule",
        "Model & AUC 2021 & AUC loss & Recall (\\%) & FPR (\\%) & FNR$_{18\\text{--}34}$ (\\%) & FNR$_{65+}$ (\\%) & Mean pred.\\ $-$ obs.\\\\\\midrule",
        *rows, "\\bottomrule\\end{tabular}"]))


def tab_mitigation(R, out):
    mt = pd.read_csv(f"{R}/mitigation.csv"); rows = []
    for m in LEARNED:
        cells = []
        for strat in ["Global", "Age-specific"]:
            d = mt[(mt.model == m) & (mt.strategy == strat)]
            y = d[d.scope == "18-34"]; o = d[d.scope == "Overall"]
            cells += [pm(y.Recall, 100, 1), pm(o.Recall, 100, 1), pm(o.FPR, 100, 1), pm(o.SelectionRate * 1000, 1, 0)]
            s = SHORT[m]; k = "G" if strat == "Global" else "A"
            mac(f"Mit{k}RecYoung{s}", f"{y.Recall.mean() * 100:.1f}"); mac(f"Mit{k}FPR{s}", f"{o.FPR.mean() * 100:.1f}")
            mac(f"Mit{k}Flag{s}", f"{o.SelectionRate.mean() * 1000:.0f}"); mac(f"Mit{k}Rec{s}", f"{o.Recall.mean() * 100:.1f}")
            mac(f"Mit{k}PPV{s}", f"{o.Precision.mean() * 100:.1f}")
        rows.append(f"{m} & " + " & ".join(cells) + "\\\\")
    write(out, "tab_mitigation", "\n".join([
        "\\begin{tabular}{@{}lcccc|cccc@{}}\\toprule",
        "& \\multicolumn{4}{c|}{Global threshold} & \\multicolumn{4}{c}{Age-specific thresholds}\\\\",
        "Model & Rec.$_{18\\text{--}34}$ & Recall & FPR & Flagged/1000 & Rec.$_{18\\text{--}34}$ & Recall & FPR & Flagged/1000\\\\\\midrule",
        *rows, "\\bottomrule\\end{tabular}"]))


def tab_compute(R, out):
    c = pd.read_csv(f"{R}/compute.csv"); rows = []
    for m in LEARNED:
        d = c[c.model == m]
        mb = d.size_kb.mean() / 1024
        rows.append(f"{m} & {pm(d.fit_s, 1, 1)} & {pm(d.infer_us, 1, 2)} & {'$<$0.01' if mb < 0.005 else f'{mb:.2f}'}\\\\")
        mac(f"Fit{SHORT[m]}", f"{d.fit_s.mean():.1f}"); mac(f"Inf{SHORT[m]}", f"{d.infer_us.mean():.2f}")
        mac(f"Size{SHORT[m]}", f"{d.size_kb.mean() / 1024:.2f}")
    write(out, "tab_compute", "\n".join([
        "\\begin{tabular}{@{}lccc@{}}\\toprule",
        "Model & Training (s) & Inference ($\\mu$s/respondent) & Serialized size (MB)\\\\\\midrule",
        *rows, "\\bottomrule\\end{tabular}"]))


def sensitivity_dup(R):
    ov = pd.read_csv(f"{R}/overall.csv")
    for m in LEARNED:
        k = ov[(ov.model == m) & (ov.rule == "sens80") & (ov.seed == 0)]
        kept = k[k["eval"] == "2015 test (duplicates kept)"].AUC.iloc[0]
        ded = k[k["eval"] == "2015 test"].AUC.iloc[0]
        mac(f"DupAUC{SHORT[m]}", f"{kept:.3f}"); mac(f"DupDelta{SHORT[m]}", f"{kept - ded:.3f}")


def extra_macros(R):
    """Range macros quoted in Results/Discussion that are not tied to one table."""
    rng = lambda ser, sc, d: (f"{ser.min() * sc:.{d}f}", f"{ser.max() * sc:.{d}f}")
    g = pd.read_csv(f"{R}/groups.csv")
    gs = g[(g["eval"] == "2015 test") & (g.rule == "sens80") & (g.attr == "sex") & g.model.isin(LEARNED)]
    for sx in ["Female", "Male"]:
        d = gs[gs.group == sx].groupby("model")
        lo, hi = rng(d.AUC.mean(), 1, 3); mac(f"AUC{sx}Lo", lo); mac(f"AUC{sx}Hi", hi)
        lo, hi = rng(d.FPR.mean(), 100, 1); mac(f"FPR{sx}Lo", lo); mac(f"FPR{sx}Hi", hi)
        lo, hi = rng(d.FNR.mean(), 100, 1); mac(f"FNR{sx}Lo", lo); mac(f"FNR{sx}Hi", hi)
    ga = g[(g["eval"] == "2015 test") & (g.rule == "sens80") & (g.attr == "age") & g.model.isin(LEARNED)]
    lo, hi = rng(ga[ga.group == "35-49"].groupby("model").AUC.mean(), 1, 3); mac("AUCMidLo", lo); mac("AUCMidHi", hi)
    lo, hi = rng(ga[ga.group == "50-64"].groupby("model").AUC.mean(), 1, 3); mac("AUCLateLo", lo); mac("AUCLateHi", hi)
    lo, hi = rng(ga[ga.group == "18-34"].groupby("model").FPR.mean(), 100, 1); mac("FPRYoungLo", lo); mac("FPRYoungHi", hi)
    t = g[(g["eval"] == "2021 temporal") & (g.rule == "sens80") & (g.attr == "age") & g.model.isin(LEARNED)]
    lo, hi = rng(t[t.group == "18-34"].groupby("model").FNR.mean(), 100, 1); mac("TFNRYoungLo", lo); mac("TFNRYoungHi", hi)
    lo, hi = rng(t[t.group == "65+"].groupby("model").FNR.mean(), 100, 1); mac("TFNROldLo", lo); mac("TFNROldHi", hi)
    c = json.load(open(f"{R}/cohort.json"))
    for a in AGE_GROUPS:
        mac(f"PrevTwentyOne{AK[a]}", f"{c['age_2021']['mean'][a] * 100:.1f}")
    mt = pd.read_csv(f"{R}/mitigation.csv"); mt = mt[mt.model.isin(LEARNED)]
    for strat, k in [("Global", "G"), ("Age-specific", "A")]:
        for a in ["18-34", "65+"]:
            d = mt[(mt.strategy == strat) & (mt.scope == a)].groupby("model")
            lo, hi = rng(d.FPR.mean(), 100, 1); mac(f"Mit{k}FPR{AK[a]}Lo", lo); mac(f"Mit{k}FPR{AK[a]}Hi", hi)
        d = mt[(mt.strategy == strat) & (mt.scope == "Overall")].groupby("model")
        lo, hi = rng(d.SelectionRate.mean(), 1000, 0); mac(f"Mit{k}FlagLo", lo); mac(f"Mit{k}FlagHi", hi)
        lo, hi = rng(d.FPR.mean(), 100, 1); mac(f"Mit{k}FPRLo", lo); mac(f"Mit{k}FPRHi", hi)
        lo, hi = rng(d.Precision.mean(), 100, 1); mac(f"Mit{k}PPVLo", lo); mac(f"Mit{k}PPVHi", hi)
        y = mt[(mt.strategy == strat) & (mt.scope == "18-34")].groupby("model").Recall.mean()
        lo, hi = rng(y, 100, 1); mac(f"Mit{k}RecYoungLo", lo); mac(f"Mit{k}RecYoungHi", hi)
    ov = pd.read_csv(f"{R}/overall.csv"); ov = ov[ov["eval"] == "2015 test"]
    svm = ov[(ov.model == "Linear SVM") & (ov.rule == "default")]
    mac("SVMDefaultMargin", f"{(svm.Accuracy.mean() - (1 - svm.prevalence.mean())) * 100:.2f}")
    mac("SVMDefaultMissed", f"{svm.FNR.mean() * 100:.1f}")
    s8 = ov[(ov.rule == "sens80") & ov.model.isin(LEARNED)].groupby("model")
    lo, hi = rng(s8.Precision.mean(), 100, 1); mac("PrecEightyLo", lo); mac("PrecEightyHi", hi)
    lo, hi = rng(s8.Accuracy.mean(), 100, 1); mac("AccEightyLo", lo); mac("AccEightyHi", hi)
    lo, hi = rng(s8.Specificity.mean(), 100, 1); mac("SpecEightyLo", lo); mac("SpecEightyHi", hi)
    cl = ov[(ov.rule == "sens80") & ov.model.isin(["Logistic Regression", "Random Forest", "XGBoost"])].groupby("model").CalInLarge.mean()
    lo, hi = rng(cl, 1, 3); mac("CalWeightedLo", lo); mac("CalWeightedHi", hi)
    pr = ov[(ov.rule == "sens80") & ov.model.isin(LEARNED)].groupby("model").apply(lambda d: (d.prevalence + d.CalInLarge).mean())
    lo, hi = rng(pr[["Logistic Regression", "Random Forest", "XGBoost"]], 100, 1); mac("MeanPredWeightedLo", lo); mac("MeanPredWeightedHi", hi)
    rb = pd.read_csv(f"{R}/robust_tests.csv")
    mac("GapTestsSig", str(int((rb[rb.kind == "gap"].p_holm < 0.05).sum()))); mac("GapTestsTotal", str(int((rb.kind == "gap").sum())))
    mac("AUCTestsMaxHolm", pval(rb[rb.kind == "auc"].p_holm.max()))


def main(R, out):
    os.makedirs(out, exist_ok=True)
    for fn in (tab_cohort, tab_tuning, tab_main, tab_delong, tab_fairness, tab_robust, tab_temporal,
               tab_mitigation, tab_compute):
        fn(R, out)
    sensitivity_dup(R)
    extra_macros(R)
    with open(f"{out}/numbers.tex", "w") as fh:
        fh.write("% AUTO-GENERATED by dfr.tables from the results directory. Do not edit by hand.\n")
        for k, v in sorted(MACROS.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    json.dump(MACROS, open(f"{out}/numbers.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
