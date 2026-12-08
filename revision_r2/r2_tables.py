"""R2: turn the analysis CSVs into the tables and numbers quoted in the manuscript, supplement and responses.
Usage: python r2_tables.py --base out/base --out out/tables [--variants out/var] [--latency out/latency/latency_r2.json]"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r2_lib as L

f3 = lambda v: f"{v:.3f}"
ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--variants", default=None); ap.add_argument("--latency", default="out/latency/latency_r2.json")
a = ap.parse_args(); B = Path(a.base); O = Path(a.out); O.mkdir(parents=True, exist_ok=True); N = {}; T = {}

core = pd.read_csv(B / "core.csv"); c05 = core[core.alpha == 0.05]
N["runs"] = int(core.groupby(["fold", "seed"]).ngroups)
N["base"] = {r: {k: float(c05[c05.rule == r][k].mean()) for k in ["worst", "recall", "overall_fu", "ben_unk"]} for r in ["class", "cp", "cpH"]}
N["base_A"] = {r: {k: float(c05[(c05.rule == r) & (c05.method == "A")][k].mean()) for k in ["worst", "recall", "overall_fu"]} for r in ["class", "cp", "cpH"]}

# ---------------- comment 1: violations by protocol (class distance and mean of ten detectors)
vp = pd.read_csv(B / "viol_protocol.csv"); v = vp[vp.alpha == 0.05]; rows = []
for g in L.PROTOS:
    r = [g]
    for m_sel, lab in [("A", "cd"), (None, "all")]:
        for rule in ["class", "cpH"]:
            x = v[(v.protocol == g) & (v.rule == rule)]; x = x[x.method == m_sel] if m_sel else x
            if not len(x): r += ["-", "-"]; continue
            if m_sel is None:                                   # run-level: mean over detectors first
                pr = x.groupby(["fold", "seed"]).fu.mean(); r += [f3(pr.mean()), f"{100 * (pr > 0.05).mean():.0f}"]
            else: r += [f3(x.fu.mean()), f"{100 * (x.fu > 0.05).mean():.0f}"]
    n = v[(v.protocol == g) & (v.method == "A") & (v.rule == "cpH")]; r.insert(1, f"{int(n.n.mean()):,}" if len(n) else "-"); rows.append(r)
T["viol_protocol"] = dict(header=["Protocol stratum", "Known test records (mean per run)", "Class distance: class-cond. rate", "runs > α (%)", "Class distance: SAFE-IoMT rate", "runs > α (%)",
                                  "Ten detectors: class-cond. rate", "runs > α (%)", "Ten detectors: SAFE-IoMT rate", "runs > α (%)"], rows=rows)
sc = pd.read_csv(B / "viol_strata_counts.csv")
def share(d): return dict(n=int(d.n_strata.sum()), exceed=float(100 * d.n_exceed.sum() / d.n_strata.sum()), exceed_bh=float(100 * d.n_exceed_bh.sum() / d.n_strata.sum()))
N["strata_exceed"] = {f"{m}_{r}": share(sc[(sc.method == m) & (sc.rule == r)]) for m in ["A"] for r in ["class", "cpH"]}
N["strata_exceed"].update({f"all_{r}": share(sc[sc.rule == r]) for r in ["class", "cpH"]})
vc = pd.read_csv(B / "viol_capture.csv"); x = vc[(vc.method == "A")].groupby(["rule", "capture"]).fu.mean().unstack(0)
N["captures_exceed"] = dict(n=int(len(x)), cpH=int((x["cpH"] > 0.05).sum()), cls=int((x["class"] > 0.05).sum()))

# ---------------- comment 1: deployment rule
dp = pd.read_csv(B / "deploy.csv"); rows = []
for scope, lab in [("known", "Single audit window (first 20% of each capture)"), ("benign", "Single audit window, benign only"), ("rolling", "Rolling window (five preceding blocks)")]:
    for m_sel, mlab in [("A", "Class distance"), (None, "Mean of ten detectors")]:
        for al in L.ALPHAS:
            x = dp[(dp.scope == scope) & (dp.alpha == al)]; x = x[x.method == m_sel] if m_sel else x
            rows.append([lab, mlab, f"{al:.2f}", f"{100 * x.triggered.mean():.0f}", f3(x.before_worst.mean()), f3(x.after_worst.mean()),
                         f3(x.before_overall.mean()), f3(x.after_overall.mean()), f3(x.before_recall.mean()), f3(x.after_recall.mean())])
T["deploy"] = dict(header=["Audit window", "Detector", "α", "Runs triggered (%)", "Worst protocol before", "after", "Overall before", "after", "Recall before", "after"], rows=rows)
x = dp[(dp.scope == "known") & (dp.alpha == 0.05)]
N["deploy"] = dict(trig=float(100 * x.triggered.mean()), before=float(x.before_worst.mean()), after=float(x.after_worst.mean()),
                   rec_before=float(x.before_recall.mean()), rec_after=float(x.after_recall.mean()), n_audit=float(x.n_audit.mean()),
                   after_exceed_runs=float(100 * (x.groupby(["fold", "seed"]).after_worst.mean() > 0.05).mean()))
N["deploy"].update(mon_sens=float(100 * x.mon_tp.sum() / max(1, (x.mon_tp + x.mon_fn).sum())), mon_spec=float(100 * x.mon_tn.sum() / max(1, (x.mon_tn + x.mon_fp).sum())),
                   mon_agree=float(100 * (x.mon_tp + x.mon_tn).sum() / (x.mon_tp + x.mon_tn + x.mon_fp + x.mon_fn).sum()), mon_n=int((x.mon_tp + x.mon_tn + x.mon_fp + x.mon_fn).sum()))
xr = dp[(dp.scope == "rolling") & (dp.alpha == 0.05)]
N["deploy_roll"] = dict(before=float(xr.before_worst.mean()), after=float(xr.after_worst.mean()), overall_before=float(xr.before_overall.mean()), overall_after=float(xr.after_overall.mean()),
                        runs_exceed_after=float(100 * (xr.groupby(["fold", "seed"]).after_worst.mean() > 0.05).mean()), A_before=float(xr[xr.method == "A"].before_worst.mean()),
                        A_after=float(xr[xr.method == "A"].after_worst.mean()), n_eval=float(xr.n_audit.mean()))
xb = dp[(dp.scope == "benign") & (dp.alpha == 0.05)]; N["deploy_benign"] = dict(before=float(xb.before_worst.mean()), after=float(xb.after_worst.mean()), rec_after=float(xb.after_recall.mean()))

# ---------------- comment 4: strata sizes, accuracy, purity
ss = pd.read_csv(B / "strata_summary.csv"); sa = pd.read_csv(B / "strata_all.csv"); rows = []
for f in L.FOLDS:
    x = ss[ss.fold == f]
    if not len(x): continue
    rows.append([f, f"{x.n_cal_total.mean():,.0f}", f"{x.n_strata_ge50.mean():.1f}", f"{x.n_strata_lt50.mean():.1f}", f"{x.min_cal_ge50.min():,.0f}", f"{x.median_cal_ge50.mean():,.0f}",
                 f"{x.cal_records_in_lt50.mean():.0f}", f"{x.known_at_pooled.mean():.0f}", f"{100 * x.acc_cal.mean():.1f}", f"{100 * x.acc_test_known.mean():.1f}", f"{100 * x.purity_cal_weighted.mean():.1f}"])
T["strata"] = dict(header=["Held-out family", "Calibration records", "Strata with ≥ 50", "Strata with < 50", "Smallest stratum ≥ 50", "Median stratum", "Calibration records in strata < 50",
                           "Known test records at pooled level", "Predicted-class accuracy, calibration (%)", "Predicted-class accuracy, known test (%)", "Stratum purity (%)"], rows=rows)
N["strata"] = dict(acc_cal=float(100 * ss.acc_cal.mean()), acc_test=float(100 * ss.acc_test_known.mean()), purity=float(100 * ss.purity_cal_weighted.mean()),
                   n_ge50=float(ss.n_strata_ge50.mean()), n_lt50=float(ss.n_strata_lt50.mean()), min_cal=int(ss.min_cal_ge50.min()), median_cal=float(ss.median_cal_ge50.mean()),
                   cal_total=float(ss.n_cal_total.mean()), other_cal=float(ss.cal_Other.mean()), other_test=float(ss.test_known_Other.mean()),
                   **{f"cal_{g}": float(ss[f"cal_{g}"].mean()) for g in L.PROTOS})

# ---------------- comment 4: protocol-indicator noise
nz = pd.read_csv(B / "noise.csv"); n5 = nz[nz.alpha == 0.05]; rows = []
order = [("none", 0.0, "none", "Reference (no noise)")] + [(mode, sh, wh, f"{'Flipped' if mode == 'flip' else 'Missing'} {int(100 * sh)}%, {'deployment only' if wh == 'test' else 'calibration and deployment'}")
                                                           for mode in ["flip", "remove"] for wh in ["test", "both"] for sh in [0.05, 0.10, 0.20]] + [("merge_other", 0.0, "both", "Other stratum dissolved")]
for mode, sh, wh, lab in order:
    x = n5[(n5["mode"] == mode) & (np.isclose(n5.share, sh)) & (n5["where"] == wh)]
    if not len(x): continue
    xa = x[x.method == "A"]
    rows.append([lab, f3(xa.worst.mean()), f3(xa.overall_fu.mean()), f3(xa.recall.mean()), f3(x.worst.mean()), f3(x.overall_fu.mean()), f3(x.recall.mean())])
    N.setdefault("noise", {})[f"{mode}_{sh}_{wh}"] = dict(worst=float(x.worst.mean()), recall=float(x.recall.mean()), worst_A=float(xa.worst.mean()))
T["noise"] = dict(header=["Protocol indicator", "Class distance: worst protocol", "overall", "recall", "Ten detectors: worst protocol", "overall", "recall"], rows=rows)

# ---------------- comment 6: cost-sensitive comparison and Pareto frontier (SAFE-IoMT rule, alpha 0.05)
lat = json.load(open(a.latency)) if Path(a.latency).exists() else None
LK = {"A": "SAFE-IoMT default (MLP + class distance), matrix form", "AE": "Autoencoder", "DeepSVDD": "Deep SVDD", "IsoForest": "Isolation Forest", "RF-MSP": "Random Forest", "XGB-MSP": "XGBoost"}
x = c05[c05.rule == "cpH"]; mech = x[x.fold.isin(L.MECH)]; rows = []; P = []
for m in L.METHODS:
    r = dict(method=m, name=L.NAMES[m], auroc=mech[mech.method == m].auroc.mean(), recall=mech[mech.method == m].recall.mean(), benign_fa=mech[mech.method == m].benign_fa.mean(),
             worst=x[x.method == m].worst.mean())
    if lat:
        key = LK.get(m, LK["A"]); e = lat["models"][key]; r["latency"] = e["latency_ms_single"]["mean"]; r["bytes"] = e["model_bytes"]
        if m in ("AE", "DeepSVDD", "IsoForest"):                # feature-space detectors still need the classifier for the class label
            c = lat["models"][LK["A"]]; r["latency"] += c["latency_ms_single"]["mean"]; r["bytes"] += c["model_bytes"]
    P.append(r)
P = pd.DataFrame(P)
obj = [("recall", 1), ("benign_fa", -1), ("worst", -1)] + ([("latency", -1), ("bytes", -1)] if lat else [])
def dominated(i, cols):
    for j in range(len(P)):
        if j == i: continue
        ge = all(s * P.loc[j, c] >= s * P.loc[i, c] for c, s in cols); gt = any(s * P.loc[j, c] > s * P.loc[i, c] for c, s in cols)
        if ge and gt: return True
    return False
P["pareto_all"] = [not dominated(i, obj) for i in range(len(P))]; P["pareto_err"] = [not dominated(i, obj[:3]) for i in range(len(P))]
for ratio in [1, 5, 10, 50]: P[f"cost_{ratio}"] = P.benign_fa + ratio * (1 - P.recall)
P.to_csv(O / "pareto.csv", index=False)
T["pareto"] = dict(header=["Detector", "AUROC", "Recall", "Benign false alarm", "Worst protocol", "Latency (ms)", "Size", "Cost 1:1", "Cost 1:10", "Cost 1:50", "On frontier"],
                   rows=[[r["name"], f3(r.auroc), f3(r.recall), f3(r.benign_fa), f3(r.worst), f"{r.latency:.2f}" if lat else "-",
                          (f"{r.bytes / 1e6:.1f} MB" if r.bytes > 1e6 else f"{r.bytes / 1e3:.1f} KB") if lat else "-", f"{r.cost_1:.2f}", f"{r.cost_10:.2f}", f"{r.cost_50:.2f}",
                          "yes" if r.pareto_all else "no"] for _, r in P.sort_values("cost_10").iterrows()])
N["pareto"] = P.set_index("method").to_dict("index")

# ---------------- comments 2-3: sensitivity variants
if a.variants:
    rows = []; V = Path(a.variants)
    labs = [("base", "Reference (44 features, exact deduplication, random split)"), ("feat42", "Rate and Srate also removed (42 features)"),
            ("neardup", "Near-duplicates removed"), ("group", "Capture- and segment-disjoint split"), ("strict", "All three together")]
    for vn, lab in labs:
        p = V / vn / "core.csv"
        if not p.exists(): continue
        d = pd.read_csv(p); d = d[d.alpha == 0.05]; nr = d.groupby(["fold", "seed"]).ngroups; r = [lab, str(nr), f"{d.n_test.mean():,.0f}"]
        e = {}
        for rule in ["class", "cpH"]:
            y = d[d.rule == rule]; e[rule] = y
            r += [f3(y.worst.mean())]
        pr = e["class"].groupby(["fold", "seed", "method"]).worst.mean() - e["cpH"].groupby(["fold", "seed", "method"]).worst.mean()
        run = pr.groupby(level=[0, 1]).mean(); det = pr.groupby(level=2).mean()
        r += [f"{e['class'].worst.mean() / e['cpH'].worst.mean():.1f}×", f"{int((det > 0).sum())}/10", f"{int((run > 0).sum())}/{len(run)}", f3(e["cpH"].overall_fu.mean()),
              f3(e["class"].recall.mean()), f3(e["cpH"].recall.mean()), f3(d[(d.rule == 'cpH') & d.fold.isin(L.MECH) & (d.method == 'A')].auroc.mean())]
        rows.append(r); N.setdefault("variants", {})[vn] = dict(cls=float(e["class"].worst.mean()), safe=float(e["cpH"].worst.mean()), rec_cls=float(e["class"].recall.mean()),
                                                                 rec_safe=float(e["cpH"].recall.mean()), det=int((det > 0).sum()), runs=int((run > 0).sum()), nruns=int(len(run)),
                                                                 overall=float(e["cpH"].overall_fu.mean()), n_test=float(d.n_test.mean()),
                                                                 auroc_A=float(d[(d.rule == 'cpH') & d.fold.isin(L.MECH) & (d.method == 'A')].auroc.mean()))
    T["variants"] = dict(header=["Variant", "Runs", "Test records", "Worst protocol: class-cond.", "SAFE-IoMT", "Reduction", "Detectors improved", "Runs improved", "Overall (SAFE-IoMT)",
                                 "Recall: class-cond.", "SAFE-IoMT", "Class-distance AUROC"], rows=rows)
    p = V / "ext_time" / "core.csv"
    if p.exists():
        d = pd.read_csv(p); d = d[d.alpha == 0.05]; rows = []
        for m in L.METHODS:
            y = d[d.method == m]; rows.append([L.NAMES[m], f3(y[y.rule == "cpH"].auroc.mean())] + [f3(y[y.rule == r][k].mean()) for r in ["class", "cpH"] for k in ["overall_fu", "worst", "recall"]])
        rows.append(["Mean of ten detectors", "-"] + [f3(d[d.rule == r][k].mean()) for r in ["class", "cpH"] for k in ["overall_fu", "worst", "recall"]])
        T["ext_time"] = dict(header=["Detector", "AUROC", "Class-cond.: overall", "worst protocol", "recall", "SAFE-IoMT: overall", "worst protocol", "recall"], rows=rows)
        N["ext_time"] = dict(runs=int(d.groupby(["fold", "seed"]).ngroups), **{f"{r}_{k}": float(d[d.rule == r][k].mean()) for r in ["class", "cpH"] for k in ["overall_fu", "worst", "recall"]},
                             A_auroc=float(d[d.method == "A"].auroc.mean()), **{f"A_{r}_worst": float(d[(d.rule == r) & (d.method == "A")].worst.mean()) for r in ["class", "cpH"]})

json.dump(dict(N=N, T=T), open(O / "tables.json", "w"), indent=1, default=float)
for k, t in T.items():
    print("\n##", k); print(pd.DataFrame(t["rows"], columns=[f"{i}:{h[:22]}" for i, h in enumerate(t["header"])]).to_string(index=False))
print(json.dumps({k: N[k] for k in N if k not in ("pareto", "noise")}, indent=0, default=float)[:2500])
