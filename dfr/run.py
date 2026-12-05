"""End-to-end experiment: tuning once, then 10 seeds of split -> fit -> evaluate -> perturb -> shift.

Usage: python -m dfr.run <brfss2015.csv> <brfss2021.csv> <outdir> [n_seeds]
"""
import json, os, pickle, sys, time
import numpy as np
import pandas as pd

from .data import AGE_GROUPS, FEATURES, PERTURBABLE, load_2015, load_2021, split
from sklearn.metrics import roc_auc_score
from .evaluation import (bootstrap_ci, by_group, delong_paired, holm, metrics,
                         permutation_gap_test, recall_gap, scores, select_threshold)
from .models import LEARNED, ADAAdaptedScore, demographics_only, make_pipeline, tune
from .perturb import LEVELS, PERTURBATIONS

RULES = ["sens80", "youden", "default"]
PRIMARY = "sens80"
ATTRS = {"age": "age_group", "sex": "sex_group"}


PART = "x"   # current stage tag; each stage writes its own part files so stages can be re-run safely


def append(path, rows):
    d, name = os.path.split(path)
    os.makedirs(f"{d}/parts", exist_ok=True)
    target = f"{d}/parts/{name[:-4]}__{PART}.csv"
    pd.DataFrame(rows).to_csv(target, mode="a", header=not os.path.exists(target), index=False)


def start_stage(out, tag):
    """Delete any partial output of this stage, then route appends to it."""
    global PART
    PART = tag
    if os.path.isdir(f"{out}/parts"):
        for f in os.listdir(f"{out}/parts"):
            if f.endswith(f"__{tag}.csv"):
                os.remove(f"{out}/parts/{f}")


def collect(out):
    """Concatenate all stage part files into the top-level CSVs read by tables/figures."""
    names = {f.split("__")[0] for f in os.listdir(f"{out}/parts")}
    for n in names:
        parts = sorted(f for f in os.listdir(f"{out}/parts") if f.startswith(n + "__"))
        pd.concat([pd.read_csv(f"{out}/parts/{f}") for f in parts]).to_csv(f"{out}/{n}.csv", index=False)


def fit_all(tr, params, seed):
    spw = (tr.y == 0).sum() / (tr.y == 1).sum()
    fitted, compute = {}, []
    for name in LEARNED:
        m = make_pipeline(name, spw, seed, params[name]); t0 = time.perf_counter()
        m.fit(tr[FEATURES], tr.y); fit_s = time.perf_counter() - t0
        fitted[name] = m
        compute.append({"model": name, "fit_s": fit_s, "size_kb": len(pickle.dumps(m)) / 1024})
    fitted["ADA-adapted score"] = ADAAdaptedScore().fit(tr[FEATURES])
    fitted["Age+Sex only"] = demographics_only(seed).fit(tr[FEATURES], tr.y)
    return fitted, compute


def evaluate_split(seed, models, thresholds, te, tag, out):
    """Overall + per-group metrics and gaps for every model and threshold rule on one test frame."""
    overall, groups, gaps = [], [], []
    for name, m in models.items():
        p = scores(m, te[FEATURES]); prob = name in LEARNED
        for rule in RULES:
            t = thresholds[name][rule]
            overall.append({"seed": seed, "eval": tag, "model": name, "rule": rule, "threshold": t,
                            **metrics(te.y, p, t, prob)})
            for attr, col in ATTRS.items():
                rows, g = by_group(te.y, p, t, te[col], prob)
                gaps.append({"seed": seed, "eval": tag, "model": name, "rule": rule, "attr": attr, **g})
                for grp, r in rows.items():
                    groups.append({"seed": seed, "eval": tag, "model": name, "rule": rule,
                                   "attr": attr, "group": grp, **r})
    append(f"{out}/overall.csv", overall); append(f"{out}/groups.csv", groups)
    append(f"{out}/gaps.csv", gaps)


def robustness(seed, models, thresholds, tr, te, out):
    rng = np.random.default_rng(1000 + seed)
    risk_sign = {c: np.sign(np.corrcoef(tr[c], tr.y)[0, 1]) or 1.0 for c in PERTURBABLE}
    base = {n: scores(m, te[FEATURES]) for n, m in models.items() if n in LEARNED}
    rows = []
    for pert, fn in PERTURBATIONS.items():
        for lvl in [0.0] + LEVELS:
            if lvl == 0:
                Xp = te[FEATURES]
            else:
                kw = {"risk_sign": risk_sign} if pert == "MNAR" else {}
                Xp = fn(te[FEATURES], lvl, rng, **kw)        # one draw shared by all models (paired)
            for name, p0 in base.items():
                p = p0 if lvl == 0 else scores(models[name], Xp)
                t = thresholds[name][PRIMARY]
                r = metrics(te.y, p, t, False)
                rows.append({"seed": seed, "model": name, "pert": pert, "level": lvl, "scope": "Overall",
                             "AUC": r["AUC"], "Recall": r["Recall"], "FNR": r["FNR"], "FPR": r["FPR"]})
                grp, g = by_group(te.y, p, t, te.age_group, False)
                for a, rr in grp.items():
                    rows.append({"seed": seed, "model": name, "pert": pert, "level": lvl, "scope": a,
                                 "AUC": rr["AUC"], "Recall": rr["Recall"], "FNR": rr["FNR"], "FPR": rr["FPR"]})
                rows.append({"seed": seed, "model": name, "pert": pert, "level": lvl, "scope": "EOD(age)",
                             "AUC": g["AUCgap"], "Recall": g["EOD"], "FNR": g["EOD"], "FPR": g["FPRgap"]})
    append(f"{out}/robust.csv", rows)


def mitigation(seed, models, va, te, out):
    """Global sensitivity-0.80 threshold vs age-specific thresholds (each chosen on validation)."""
    rows = []
    for name in LEARNED:
        pv, pt = scores(models[name], va[FEATURES]), scores(models[name], te[FEATURES])
        tg = select_threshold(va.y, pv, PRIMARY)
        per = {a: select_threshold(va.y[va.age_group == a], pv[va.age_group == a], PRIMARY)
               for a in AGE_GROUPS}
        t_vec = te.age_group.map(per).values
        for strat, thr in [("Global", np.full(len(te), tg)), ("Age-specific", t_vec)]:
            yhat = (pt >= thr).astype(int)
            # metrics() takes a scalar threshold; pass decisions as scores with t=0.5
            r = metrics(te.y, yhat.astype(float), 0.5, False)
            rows.append({"seed": seed, "model": name, "strategy": strat, "scope": "Overall", **r})
            for a in AGE_GROUPS:
                k = (te.age_group == a).values
                rr = metrics(te.y[k], yhat[k].astype(float), 0.5, False)
                rows.append({"seed": seed, "model": name, "strategy": strat, "scope": a, **rr,
                             "threshold": per[a] if strat == "Age-specific" else tg})
    append(f"{out}/mitigation.csv", rows)


def seed0_inference(models, thresholds, te, out, n_boot, n_perm):
    """Test-set uncertainty and hypothesis tests on the seed-0 split (H1, H2 and paired AUCs)."""
    P = {n: scores(models[n], te[FEATURES]) for n in models}
    y = te.y.values
    ci = []
    for n in models:
        t = thresholds[n][PRIMARY]; yh = (P[n] >= t).astype(int); ag = te.age_group.values
        lo, hi = bootstrap_ci(roc_auc_score, y, P[n], n_boot=n_boot)
        rlo, rhi = bootstrap_ci(lambda yy, hh: ((yy == 1) & (hh == 1)).sum() / (yy == 1).sum(), y, yh, n_boot=n_boot)
        elo, ehi = bootstrap_ci(recall_gap, y, yh, ag, n_boot=n_boot)
        ci.append({"model": n, "AUC_lo": lo, "AUC_hi": hi, "Recall_lo": rlo, "Recall_hi": rhi,
                   "EODage_lo": elo, "EODage_hi": ehi})
    pd.DataFrame(ci).to_csv(f"{out}/seed0_bootstrap.csv", index=False)

    pairs = [(a, b) for i, a in enumerate(LEARNED) for b in LEARNED[i + 1:]]
    dl = [dict(zip(["model_1", "model_2", "diff", "z", "p"], (a, b, *delong_paired(y, P[a], P[b]))))
          for a, b in pairs]
    dl = pd.DataFrame(dl); dl["p_holm"] = holm(dl.p); dl.to_csv(f"{out}/seed0_delong.csv", index=False)

    tests = []
    for n in LEARNED:
        t = thresholds[n][PRIMARY]
        for attr, col in ATTRS.items():
            for stat, k in [("EOD", n_perm), ("AUCgap", n_perm // 2)]:
                obs, pval = permutation_gap_test(y, P[n], t, te[col].values, stat, k)
                tests.append({"model": n, "attr": attr, "stat": stat, "observed": obs, "p": pval})
    tests = pd.DataFrame(tests)
    tests["p_holm"] = np.nan
    for attr in ATTRS:
        k = tests.attr == attr; tests.loc[k, "p_holm"] = holm(tests.loc[k, "p"])
    tests.to_csv(f"{out}/seed0_permutation.csv", index=False)

    # curves for figures
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import roc_curve
    curves = []
    for n in LEARNED:
        fpr, tpr, _ = roc_curve(y, P[n])
        idx = np.linspace(0, len(fpr) - 1, 300).astype(int)
        curves += [{"model": n, "kind": "roc", "group": "Overall", "x": fpr[i], "y": tpr[i]} for i in idx]
        for a in AGE_GROUPS:
            k = (te.age_group == a).values
            fx, fy = calibration_curve(y[k], P[n][k], n_bins=10, strategy="quantile")
            curves += [{"model": n, "kind": "calibration", "group": a, "x": px, "y": py}
                       for px, py in zip(fy, fx)]
    pd.DataFrame(curves).to_csv(f"{out}/seed0_curves.csv", index=False)


def setup(p2015, p2021, out):
    os.makedirs(out, exist_ok=True)
    d15, d21 = load_2015(p2015), load_2021(p2021)
    return d15, d21, load_2015(p2015, dedup=False)


def stage_tune(d15, d21, raw15, out):
    json.dump({"n_2015_raw": len(raw15), "n_2015_dedup": len(d15), "n_2021_dedup": len(d21),
               "prev_2015": d15.y.mean(), "prev_2021": d21.y.mean(),
               "age_2015": d15.groupby("age_group").y.agg(["size", "mean"]).to_dict(),
               "age_2021": d21.groupby("age_group").y.agg(["size", "mean"]).to_dict(),
               "sex_2015": d15.groupby("sex_group").y.agg(["size", "mean"]).to_dict()},
              open(f"{out}/cohort.json", "w"), indent=1, default=float)
    tr0, _, _ = split(d15, 0)
    from sklearn.model_selection import train_test_split
    sub = tr0 if len(tr0) <= 50000 else train_test_split(tr0, train_size=50000, stratify=tr0.y, random_state=0)[0]
    tuned = json.load(open(f"{out}/tuning.json")) if os.path.exists(f"{out}/tuning.json") else {}
    for name in [n for n in LEARNED if n not in tuned]:
        t0 = time.time(); params, cv_auc = tune(name, sub, sub.y.values)
        tuned[name] = {"params": params, "cv_auc": cv_auc, "tune_s": time.time() - t0}
        print(name, tuned[name], flush=True)
    json.dump(tuned, open(f"{out}/tuning.json", "w"), indent=1, default=str)


def thresholds_for(models, va):
    th = {n: {r: select_threshold(va.y, scores(m, va[FEATURES]), r) for r in RULES} for n, m in models.items()}
    th["ADA-adapted score"]["default"] = 5 / 9 - 1e-9      # native ADA cut-off (>= 5 points)
    return th


def stage_seed(seed, d15, d21, out):
    t0 = time.time(); start_stage(out, f"seed{seed}")
    params = {n: json.load(open(f"{out}/tuning.json"))[n]["params"] for n in LEARNED}
    tr, va, te = split(d15, seed)
    models, compute = fit_all(tr, params, seed)
    thresholds = thresholds_for(models, va)
    for c in compute:
        t1 = time.perf_counter(); scores(models[c["model"]], te[FEATURES])
        c.update(seed=seed, infer_us=(time.perf_counter() - t1) / len(te) * 1e6)
    append(f"{out}/compute.csv", compute)
    evaluate_split(seed, models, thresholds, te, "2015 test", out)
    evaluate_split(seed, models, thresholds, d21, "2021 temporal", out)
    robustness(seed, models, thresholds, tr, te, out)
    mitigation(seed, models, va, te, out)
    print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    return models, thresholds, te


def stage_extras(d15, raw15, out, n_boot, n_perm):
    """Seed-0 inference (bootstrap, DeLong, permutation) and the duplicate-retention sensitivity run."""
    t0 = time.time(); start_stage(out, "extras")
    params = {n: json.load(open(f"{out}/tuning.json"))[n]["params"] for n in LEARNED}
    tr, va, te = split(d15, 0)
    models, _ = fit_all(tr, params, 0)
    seed0_inference(models, thresholds_for(models, va), te, out, n_boot, n_perm)
    trd, vad, ted = split(raw15, 0)
    md, _ = fit_all(trd, params, 0)
    evaluate_split(0, md, thresholds_for(md, vad), ted, "2015 test (duplicates kept)", out)
    print(f"extras done in {time.time() - t0:.0f}s", flush=True)


def main(p2015, p2021, out, n_seeds=10, n_boot=1000, n_perm=1000):
    """Run everything in one process (used for the smoke test)."""
    d15, d21, raw15 = setup(p2015, p2021, out)
    stage_tune(d15, d21, raw15, out)
    for seed in range(n_seeds):
        stage_seed(seed, d15, d21, out)
    stage_extras(d15, raw15, out, n_boot, n_perm)
    collect(out)


if __name__ == "__main__":
    # python -m dfr.run <2015> <2021> <out> <stage> [args]; stage = tune | seed N | extras | collect | all
    a = sys.argv; p15, p21, out, stage = a[1], a[2], a[3], a[4]
    if stage == "collect":
        collect(out)
    elif stage == "all":
        main(p15, p21, out, *(int(x) for x in a[5:8]))
    else:
        d15, d21, raw15 = setup(p15, p21, out)
        if stage == "tune":
            stage_tune(d15, d21, raw15, out)
        elif stage == "seed":
            for sd in a[5:]:
                stage_seed(int(sd), d15, d21, out)
        elif stage == "extras":
            stage_extras(d15, raw15, out, int(a[5]), int(a[6]))
