"""Aggregate the revision run into the manuscript's tables, statistics and figures.
Usage: python aggregate.py --res results_rev --cache <dir with train_cap/test_cap> --out paper_rev
"""
import argparse, glob, json, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import safe_iomt as S
import revision as R

ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results_rev"); ap.add_argument("--cache", required=True)
ap.add_argument("--out", default="paper_rev"); ap.add_argument("--B", type=int, default=1000); ap.add_argument("--quick", action="store_true")
a = ap.parse_args(); RES, OUT = Path(a.res), Path(a.out); OUT.mkdir(exist_ok=True)
NAMES = {"AE": "Autoencoder", "A": "Class distance", "SAFE": "Entropy + distance", "RF-MSP": "RF-MSP",
         "IsoForest": "Isolation Forest", "DeepSVDD": "Deep SVDD", "Energy": "Energy", "XGB-MSP": "XGB-MSP",
         "U": "Entropy", "MSP": "MSP"}
DET = list(NAMES)
MECH = ["MQTT", "Recon", "Spoofing", "TCPIP-Flood"]
SAFE_R = "class+protocol-H"
RULE_NAMES = {"class": "Class-conditional conformal", "class+protocol-H": "Class × protocol conformal (SAFE-IoMT)",
              "class+protocol": "Class × protocol, pooled fallback", "class+protocol-H-W": "Shift-aware SAFE-IoMT (weighted)",
              "protocol-quantile": "Per-protocol quantile threshold", "class+protocol-corr": "Class-conditional + per-protocol correction",
              "class-W": "Drift-aware (weighted) class-conditional", "class+protocol-W": "Weighted class × protocol, pooled fallback"}
Rs = [json.load(open(p)) for p in sorted(glob.glob(str(RES / "open" / "*_s*.json")))]
Rs = [r for r in Rs if "methods" in r]
print("runs:", len(Rs))
lines = []
def say(*x):
    s = " ".join(str(v) for v in x); print(s); lines.append(s)
def G(r, m, rule, al, key): return r["methods"][m][rule][str(al)][key]
def mean_over(m, rule, al, key, folds=None):
    return float(np.nanmean([G(r, m, rule, al, key) for r in Rs if folds is None or r["fold"] in folds]))

# ------------------------------------------------------------------ dedup audit
DA = json.load(open(RES / "dedup_audit.json")); say("DEDUP", json.dumps(DA))
if (RES / "closed_dedup_audit.json").exists(): say("CLOSED DEDUP", json.dumps(json.load(open(RES / "closed_dedup_audit.json"))))

# ------------------------------------------------------------------ Table 4 (mechanism-distinct, class x protocol @0.05)
rows = []
for m in DET:
    rr = [r for r in Rs if r["fold"] in MECH]
    d = dict(detector=NAMES[m], auroc=np.mean([r["methods"][m]["auroc"] for r in rr]), auprc=np.mean([r["methods"][m]["auprc"] for r in rr]),
             tpr5=np.mean([r["methods"][m]["tpr_at_5fpr_benign"] for r in rr]))
    for k in ["unknown_recall", "benign_false_alarm", "openset_macro_f1", "benign_to_unknown", "benign_to_known_attack", "known_attack_to_unknown"]:
        d[k] = mean_over(m, SAFE_R, 0.05, k, MECH)
    rows.append(d)
T4 = pd.DataFrame(rows).sort_values("auroc", ascending=False).round(3); T4.to_csv(OUT / "table4.csv", index=False); say("\nTABLE 4\n" + T4.to_string(index=False))
for f in MECH:
    say("AUROC fold", f, {NAMES[m]: round(float(np.mean([r["methods"][m]["auroc"] for r in Rs if r["fold"] == f])), 3) for m in DET})
dd = {(f, m): np.mean([r["methods"][m]["auroc"] for r in Rs if r["fold"] == f]) for f in ["DDoS", "DoS"] for m in DET}
say("DDoS/DoS folds detector mean AUROC range", round(min(dd.values()), 3), round(max(dd.values()), 3))
fs = [NAMES[m] for m in ["AE", "A", "SAFE", "RF-MSP", "IsoForest", "DeepSVDD"]]
say("feature-space range mech", T4[T4.detector.isin(fs)].auroc.min(), T4[T4.detector.isin(fs)].auroc.max())
tc = {NAMES[m]: round(float(np.mean([r["methods"][m]["auroc"] for r in Rs if r["fold"] == "TCPIP-Flood"])), 3) for m in DET}; say("TCPIP fold AUROC", tc)

# ------------------------------------------------------------------ Table 5 and all rules (mean over 10 detectors)
rows = []
for al in [0.01, 0.05, 0.1]:
    for rule in R.RULES:
        rows.append(dict(rule=RULE_NAMES[rule], alpha=al,
                         overall=np.mean([mean_over(m, rule, al, "known_false_unknown") for m in DET]),
                         worst=np.mean([mean_over(m, rule, al, "worst_protocol_known_false_unknown") for m in DET]),
                         a_benign_unknown=np.mean([mean_over(m, rule, al, "benign_to_unknown") for m in DET]),
                         b_benign_known_attack=np.mean([mean_over(m, rule, al, "benign_to_known_attack") for m in DET]),
                         c_katt_unknown=np.mean([mean_over(m, rule, al, "known_attack_to_unknown") for m in DET]),
                         d_unknown_recall=np.mean([mean_over(m, rule, al, "unknown_recall") for m in DET]),
                         d_unknown_recall_mech=np.mean([mean_over(m, rule, al, "unknown_recall", MECH) for m in DET])))
T5 = pd.DataFrame(rows).round(3); T5.to_csv(OUT / "table5_all_rules.csv", index=False); say("\nTABLE 5 (all rules)\n" + T5.to_string(index=False))
rowsA = []
for al in [0.01, 0.05, 0.1]:
    for rule in R.RULES:
        rowsA.append(dict(rule=rule, alpha=al, **{k: mean_over("A", rule, al, k) for k in
                     ["known_false_unknown", "worst_protocol_known_false_unknown", "benign_to_unknown", "benign_to_known_attack",
                      "known_attack_to_unknown", "unknown_recall"]}, recall_mech=mean_over("A", rule, al, "unknown_recall", MECH)))
TA = pd.DataFrame(rowsA).round(3); TA.to_csv(OUT / "rules_default_detector.csv", index=False); say("\nRULES, class distance\n" + TA.to_string(index=False))

# ------------------------------------------------------------------ Figure 2 values + paired tests
rows = []; diffs_w = []; diffs_r = {al: [] for al in [0.01, 0.05, 0.1]}
keyrun = [(r["fold"], r["seed"]) for r in Rs]
for m in DET:
    wc = np.array([G(r, m, "class", 0.05, "worst_protocol_known_false_unknown") for r in Rs])
    wp = np.array([G(r, m, SAFE_R, 0.05, "worst_protocol_known_false_unknown") for r in Rs])
    p = wilcoxon(wc, wp, alternative="greater").pvalue
    rows.append(dict(detector=NAMES[m], worst_class=wc.mean(), worst_cp=wp.mean(), ratio=wc.mean() / wp.mean(),
                     runs_improved=int((wp < wc).sum()), n=len(wc), wilcoxon_p=p))
FIG2 = pd.DataFrame(rows).round(4); FIG2.to_csv(OUT / "figure2_values.csv", index=False); say("\nFIG2 + Wilcoxon (30 fold-seed pairs)\n" + FIG2.to_string(index=False))
mw = np.array([[G(r, m, "class", 0.05, "worst_protocol_known_false_unknown") for m in DET] for r in Rs]).mean(1)
mp = np.array([[G(r, m, SAFE_R, 0.05, "worst_protocol_known_false_unknown") for m in DET] for r in Rs]).mean(1)
say("Mean-over-detectors worst-protocol, 30 pairs: class", mw.mean().round(4), "cp", mp.mean().round(4),
    "Wilcoxon p", wilcoxon(mw, mp, alternative="greater").pvalue, "improved", int((mp < mw).sum()))
for al in [0.01, 0.05, 0.1]:
    for rule in [SAFE_R, "class+protocol", "class+protocol-H-W", "class+protocol-W", "protocol-quantile", "class+protocol-corr", "class-W"]:
        rc = np.array([[G(r, m, "class", al, "unknown_recall") for m in DET] for r in Rs]).mean(1)
        rp = np.array([[G(r, m, rule, al, "unknown_recall") for m in DET] for r in Rs]).mean(1)
        d = rp - rc; bs = [np.random.default_rng(i).choice(d, len(d)).mean() for i in range(5000)]
        say(f"Recall {rule} minus class @ {al}: mean diff {d.mean():.4f} CI [{np.percentile(bs, 2.5):.4f},{np.percentile(bs, 97.5):.4f}] "
            f"Wilcoxon two-sided p={wilcoxon(rp, rc).pvalue:.3g}")
        if rule == SAFE_R:
            wc_ = np.array([[G(r, m, "class", al, "worst_protocol_known_false_unknown") for m in DET] for r in Rs]).mean(1)
            wp_ = np.array([[G(r, m, rule, al, "worst_protocol_known_false_unknown") for m in DET] for r in Rs]).mean(1)
            say(f"  worst-protocol @ {al}: class {wc_.mean():.3f} cp {wp_.mean():.3f} ratio {wc_.mean()/wp_.mean():.2f} Wilcoxon p={wilcoxon(wc_, wp_, alternative='greater').pvalue:.3g} improved {(wp_ < wc_).sum()}/30")

# ------------------------------------------------------------------ fallback, Other, strata/capture violations
fb = []
for r in Rs:
    for m in DET:
        f_ = r["methods"][m]["fallback"]["cp"]; fb.append(dict(fold=r["fold"], seed=r["seed"], method=m, **f_))
FB = pd.DataFrame(fb); FB.to_csv(OUT / "fallback_all.csv", index=False)
say("\nFALLBACK (class x protocol):", FB.groupby("method")[["n_strata_cal", "n_strata_test", "n_strata_test_fallback", "test_records_fallback",
    "test_known_fallback", "test_records_fallback_frac"]].mean().round(4).to_string())
say("FALLBACK overall mean frac test records", FB.test_records_fallback_frac.mean(), "max", FB.test_records_fallback_frac.max(),
    "mean records", FB.test_records_fallback.mean(), "of n_test", Rs[0]["n_test"])
fbA = FB[FB.method == "A"]; say("FALLBACK class distance: mean records", fbA.test_records_fallback.mean(), "known", fbA.test_known_fallback.mean(),
    "frac", fbA.test_records_fallback_frac.mean(), "range", fbA.test_records_fallback.min(), fbA.test_records_fallback.max())
fh = pd.DataFrame([dict(method=m, **r["methods"][m]["fallback"]["cp-H"]) for r in Rs for m in DET]); say("FALLBACK-H (mean per run):", fh.drop(columns="method").mean().round(2).to_dict(), "max", fh.drop(columns="method").max().to_dict())
fbc = pd.DataFrame([dict(method=m, **r["methods"][m]["fallback"]["cls"]) for r in Rs for m in DET]); say("FALLBACK class rule: max frac", fbc.test_records_fallback_frac.max())
pc = pd.DataFrame([r["protocol_counts"]["test"] for r in Rs[:1]]); say("Protocol counts test (dedup):", Rs[0]["protocol_counts"]["test"], "n_test", Rs[0]["n_test"])
say("Other in calibration by fold (seed0):", {r["fold"]: r["protocol_counts"]["cal"].get("Other", 0) for r in Rs if r["seed"] == 0},
    "cal sizes", {r["fold"]: r["n_cal"] for r in Rs if r["seed"] == 0})
oth = [(r["fold"], r["methods"]["A"][SAFE_R]["0.05"]["by_protocol"].get("Other", {})) for r in Rs if r["seed"] == 0]; say("Other stratum, A cp@0.05:", oth)

def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p); q = p[o] * n / np.arange(1, n + 1); q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out
viol = []
for r in Rs:
    for m in DET:
        for rule in ["class", "class+protocol", SAFE_R, "class+protocol-W", "class+protocol-H-W"]:
            st = pd.DataFrame(r["methods"][m][rule]["strata@0.05"])
            st = st[st.n_test_known >= 100]
            q = bh(st.p_exceed.to_numpy()) if len(st) else []
            cap = pd.DataFrame(r["methods"][m][rule]["captures@0.05"]).T
            viol.append(dict(fold=r["fold"], seed=r["seed"], method=m, rule=rule, n_strata=len(st),
                             frac_strata_above=float((st.false_unknown > 0.05).mean()) if len(st) else np.nan,
                             frac_strata_sig=float((np.asarray(q) < 0.05).mean()) if len(st) else np.nan,
                             frac_strata_above_2x=float((st.false_unknown > 0.10).mean()) if len(st) else np.nan,
                             frac_known_in_sig=float(st.n_test_known[np.asarray(q) < 0.05].sum() / st.n_test_known.sum()) if len(st) else np.nan,
                             n_caps=len(cap), frac_caps_above=float((cap.false_unknown > 0.05).mean()),
                             max_cap=float(cap.false_unknown.max()), median_cap=float(cap.false_unknown.median())))
V = pd.DataFrame(viol); V.to_csv(OUT / "violations_all.csv", index=False)
VS = V.groupby("rule")[["n_strata", "frac_strata_above", "frac_strata_sig", "frac_strata_above_2x", "frac_known_in_sig", "n_caps", "frac_caps_above", "max_cap", "median_cap"]].mean().round(3)
say("\nVIOLATIONS (mean over detectors, folds, seeds; strata with >=100 known test records; BH-adjusted one-sided binomial)\n" + VS.to_string())
VA = V[V.method == "A"].groupby("rule")[["n_strata", "frac_strata_above", "frac_strata_sig", "frac_caps_above", "max_cap", "median_cap"]].mean().round(3)
say("VIOLATIONS class distance\n" + VA.to_string()); VS.to_csv(OUT / "violations_summary.csv")
# per-capture table for the class distance (mean over folds and seeds, class x protocol)
capt = {}
for r in Rs:
    for c, v in r["methods"]["A"][SAFE_R]["captures@0.05"].items():
        capt.setdefault(c, []).append(v["false_unknown"])
CT = pd.DataFrame({c: dict(mean=np.mean(v), max=np.max(v), runs=len(v)) for c, v in capt.items()}).T.round(3)
CT.to_csv(OUT / "captures_class_distance_cp.csv"); say("PER-CAPTURE FU (A, cp@0.05)\n" + CT.to_string())
capt = {}
for r in Rs:
    for c, v in r["methods"]["A"]["class"]["captures@0.05"].items():
        capt.setdefault(c, []).append(v["false_unknown"])
CT2 = pd.DataFrame({c: dict(mean=np.mean(v), max=np.max(v)) for c, v in capt.items()}).T.round(3); CT2.to_csv(OUT / "captures_class_distance_class.csv")

# ------------------------------------------------------------------ group-aware cluster bootstrap CIs
D = {"train": dict(np.load(Path(a.cache) / "train_cap.npz")), "test": dict(np.load(Path(a.cache) / "test_cap.npz"))}
if a.quick:
    r_ = np.random.default_rng(0)
    for s_ in ["train", "test"]:
        n = len(D[s_]["X"]); m_ = np.sort(r_.choice(n, n // 40, replace=False))
        D[s_] = {k: (v[m_] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in D[s_].items()}
cols = list(D["train"]["cols"]); keep = [i for i, c in enumerate(cols) if c not in S.LEAK_FEATURES]
D2, _ = R.dedup_data(D, keep); cl = D2["test"]["cluster"]; capc = D2["test"]["capture"]; ncl = int(cl.max()) + 1
cl_cap = pd.Series(capc).groupby(cl).first().reindex(range(ncl)).to_numpy()
rng = np.random.default_rng(0); W = np.zeros((a.B, ncl))
for c in np.unique(cl_cap):
    ids = np.where(cl_cap == c)[0]
    for b in range(a.B): W[b] += np.bincount(rng.choice(ids, len(ids)), minlength=ncl)
CNT = {}
for r in Rs:
    z = np.load(RES / "open" / f"counts_{r['fold']}_s{r['seed']}.npz"); CNT[(r["fold"], r["seed"])] = {k: z[k] for k in z.files}
def ci_stat(m, rule, al, num, den, folds=None):
    key = f"{m}__{rule}__{al}"; runs = [k for k in CNT if folds is None or k[0] in folds]
    colsn = R.FULL_COLS if CNT[runs[0]][key].shape[1] == len(R.FULL_COLS) else R.COUNT_COLS
    i, j = colsn.index(num), colsn.index(den)
    pt, bs = [], []
    for k in runs:
        C = CNT[k][key].astype(float);
        if C[:, j].sum() == 0: continue
        pt.append(C[:, i].sum() / C[:, j].sum()); s = W @ C[:, [i, j]]; bs.append(s[:, 0] / np.maximum(s[:, 1], 1e-12))
    bs = np.nanmean(np.array(bs), 0); return float(np.mean(pt)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
def ci_worst(m, rule, al, folds=None):
    key = f"{m}__{rule}__{al}"; runs = [k for k in CNT if folds is None or k[0] in folds]; pt, bs = [], []
    for k in runs:
        C = CNT[k][key].astype(float); colsn = R.FULL_COLS if C.shape[1] == len(R.FULL_COLS) else R.COUNT_COLS
        ps = [g for g in R.PROTOS if C[:, colsn.index(f"{g}_known_n")].sum() >= 100]
        num = np.stack([C[:, colsn.index(f"{g}_known_unk")] for g in ps], 1); den = np.stack([C[:, colsn.index(f"{g}_known_n")] for g in ps], 1)
        pt.append((num.sum(0) / den.sum(0)).max()); bs.append(((W @ num) / np.maximum(W @ den, 1e-12)).max(1))
    bs = np.mean(np.array(bs), 0); return float(np.mean(pt)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
CI = []
for m in ["A", "SAFE", "AE", "RF-MSP"]:
    for rule in R.RULES:
        for al in R.ALPHA_STORE:
            row = dict(method=NAMES[m], rule=rule, alpha=al)
            for nm, (n_, d_) in dict(a_benign_unknown=("ben_unk", "ben_n"), b_benign_known_attack=("ben_katt", "ben_n"),
                                     c_katt_unknown=("katt_unk", "katt_n"), d_unknown_recall=("unk_flag", "unk_n"),
                                     overall=("known_unk", "known_n")).items():
                row[nm] = "%.3f [%.3f, %.3f]" % ci_stat(m, rule, al, n_, d_)
            row["d_unknown_recall_mech"] = "%.3f [%.3f, %.3f]" % ci_stat(m, rule, al, "unk_flag", "unk_n", MECH)
            row["worst"] = "%.3f [%.3f, %.3f]" % ci_worst(m, rule, al)
            CI.append(row)
CIT = pd.DataFrame(CI); CIT.to_csv(OUT / "decomposition_ci.csv", index=False)
say("\nDECOMPOSITION WITH CLUSTER-BOOTSTRAP 95% CI (capture-stratified, 200-record blocks)\n" + CIT[CIT.alpha == 0.05].to_string(index=False))
# per protocol and per class CIs (class distance, alpha 0.05)
rows = []
for rule in ["class", SAFE_R]:
    for g in R.PROTOS:
        row = dict(rule=rule, stratum=g)
        for nm, (n_, d_) in dict(a=("ben_unk", "ben_n"), b=("ben_katt", "ben_n"), c=("katt_unk", "katt_n"), d=("unk_flag", "unk_n"),
                                 known_fu=("known_unk", "known_n")).items():
            try: row[nm] = "%.3f [%.3f, %.3f]" % ci_stat("A", rule, 0.05, f"{g}_{n_}" if nm != "known_fu" else f"{g}_known_unk", f"{g}_{d_}" if nm != "known_fu" else f"{g}_known_n")
            except Exception: row[nm] = "n/a"
        rows.append(row)
    for f in S.FAMILIES + ["UNKNOWN"]:
        try: rows.append(dict(rule=rule, stratum="class:" + f, flagged="%.3f [%.3f, %.3f]" % ci_stat("A", rule, 0.05, f"cls_{f}_flag", f"cls_{f}_n")))
        except Exception: pass
PP = pd.DataFrame(rows); PP.to_csv(OUT / "per_protocol_class_ci.csv", index=False); say("\nPER PROTOCOL / CLASS CI (class distance, 0.05)\n" + PP.to_string(index=False))

# ------------------------------------------------------------------ LW, beta, domain, exchangeable, ablation
lw = np.array([r["lw_shrinkage"] for r in Rs]); say("\nLW shrinkage mean", lw.mean(), "min", lw.min(), "max", lw.max(), "median", np.median(lw))
rows = []
for d in [str(x) for x in R.LW_GRID] + ["LW"]:
    rows.append(dict(shrinkage=d, auroc_mech=np.mean([r["lw_sensitivity"][d]["auroc"] for r in Rs if r["fold"] in MECH]),
                     auroc_all=np.mean([r["lw_sensitivity"][d]["auroc"] for r in Rs]),
                     worst_class=np.mean([r["lw_sensitivity"][d]["class"]["worst_protocol_known_false_unknown"] for r in Rs]),
                     worst_cp=np.mean([r["lw_sensitivity"][d][SAFE_R]["worst_protocol_known_false_unknown"] for r in Rs]),
                     overall_cp=np.mean([r["lw_sensitivity"][d][SAFE_R]["known_false_unknown"] for r in Rs]),
                     recall_cp=np.mean([r["lw_sensitivity"][d][SAFE_R]["unknown_recall"] for r in Rs])))
LW = pd.DataFrame(rows).round(3); LW.to_csv(OUT / "lw_sensitivity.csv", index=False); say("LW SENSITIVITY\n" + LW.to_string(index=False))
B = {f: json.load(open(RES / "open" / f"beta_{f}.json")) for f in S.FOLDS}; say("\nBETA SELECTION", json.dumps(B))
say("Domain AUROC mean", np.mean([r["domain_auroc"] for r in Rs]), "range", min(r["domain_auroc"] for r in Rs), max(r["domain_auroc"] for r in Rs))
say("Weight quantiles test (median of runs)", np.median([r["weight_quantiles"]["test"] for r in Rs], 0), "cal", np.median([r["weight_quantiles"]["cal"] for r in Rs], 0))
for k in ["A|class", "A|class+protocol", "A|class+protocol-H", "SAFE|class"]:
    say("Exchangeable", k, {al: round(float(np.mean([r["exchangeable_reference"][k][str(al)]["overall"] for r in Rs])), 4) for al in R.ALPHA_GRID},
        "worst", {al: round(float(np.mean([r["exchangeable_reference"][k][str(al)]["worst"] for r in Rs])), 4) for al in R.ALPHA_GRID})
for rule in ["class", "class+protocol", SAFE_R, "class+protocol-W", "class+protocol-H-W"]:
    say("Class distance realised overall", rule, [round(mean_over("A", rule, al, "known_false_unknown"), 4) for al in R.ALPHA_GRID])
    say("Class distance worst", rule, [round(mean_over("A", rule, al, "worst_protocol_known_false_unknown"), 3) for al in R.ALPHA_GRID])
br = [r["benign_reference"]["0.01"] for r in Rs]
say("Benign-reference @0.01: known attacks flagged", np.mean([b["known_attack_to_unknown"] for b in br]), "open-set F1", np.mean([b["openset_macro_f1"] for b in br]))
d = np.array([r["methods"]["SAFE"]["auroc"] - r["methods"]["A"]["auroc"] for r in Rs]); bs = [np.random.default_rng(i).choice(d, len(d)).mean() for i in range(5000)]
say("Fused minus class distance AUROC", d.mean(), np.percentile(bs, [2.5, 97.5]), "fused wins", int((d > 0).sum()), "of", len(d))
say("Selected beta", {f: B[f]["beta"] for f in B})
say("benign->known attack (A, cp@0.05, all folds)", mean_over("A", SAFE_R, 0.05, "benign_to_known_attack"))
say("n_test dedup", Rs[0]["n_test"], "n_benign", Rs[0]["n_benign"])

# ------------------------------------------------------------------ closed set
cr = [json.load(open(p)) for p in glob.glob(str(RES / "closed" / "*.json"))]
if cr:
    C = pd.DataFrame([dict(featset=c["featset"], task=c["task"], model=c["model"], seed=c["seed"], split=sp, acc=c[sp]["accuracy"], f1=c[sp]["macro_f1"], n=c[sp]["n"])
                      for c in cr for sp in ["full", "dedup"]])
    T3 = C.groupby(["split", "featset", "model", "task"])[["acc", "f1", "n"]].mean().round(4); T3.to_csv(OUT / "table3_closed.csv"); say("\nTABLE 3 closed\n" + T3.to_string())
    for c in cr:
        if c["featset"] == "clean" and c["task"] == "6class" and c["seed"] == 0:
            M = np.array(c["dedup"]["confusion"]); cls = c["dedup"]["classes"]; err = M.sum(1) - np.diag(M)
            say("clean 6class", c["model"], "errors by true class", dict(zip(cls, err.tolist())), "DoS+DDoS share", (err[cls.index("DoS")] + err[cls.index("DDoS")]) / err.sum())
open(OUT / "paper_numbers_rev.txt", "w", encoding="utf-8").write("\n".join(lines))

# ------------------------------------------------------------------ figures
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
# Fig 1 ROC (seed 0, mechanism-distinct folds)
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True, sharey=True)
for ax, f in zip(axs.ravel(), MECH):
    z = np.load(RES / "open" / f"scores_{f}_s0.npz")
    for m, ls in zip(["AE", "A", "RF-MSP", "IsoForest", "DeepSVDD", "Energy", "MSP"], ["-", "-", "--", "-.", ":", "--", "-."]):
        fpr, tpr, _ = roc_curve(z["is_unk"], z[m]); from sklearn.metrics import auc
        ax.plot(fpr, tpr, lw=1.1, ls=ls, label=f"{NAMES[m]} ({auc(fpr, tpr):.2f})")
    ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.6); ax.set_title({"TCPIP-Flood": "TCP/IP floods"}.get(f, f), fontsize=8)
    ax.legend(fontsize=5.5, loc="lower right")
for ax in axs[1]: ax.set_xlabel("False-positive rate")
for ax in axs[:, 0]: ax.set_ylabel("True-positive rate")
fig.tight_layout(); fig.savefig(OUT / "fig1_roc.png", dpi=300); plt.close(fig)
# Fig 2 detectors
fig, ax = plt.subplots(figsize=(3.6, 3.4)); F2 = FIG2.sort_values("worst_class")
y = np.arange(len(F2)); ax.hlines(y, F2.worst_cp, F2.worst_class, color="#bbbbbb", lw=1.2)
ax.plot(F2.worst_class, y, "o", color="#d1495b", ms=4, label="Class-conditional"); ax.plot(F2.worst_cp, y, "s", color="#2a7fbe", ms=4, label="Class × protocol (SAFE-IoMT)")
ax.axvline(0.05, color="k", ls=":", lw=0.8); ax.set_yticks(y); ax.set_yticklabels(F2.detector); ax.set_xlabel("Worst-protocol false-unknown rate")
ax.legend(fontsize=6, loc="lower right"); fig.tight_layout(); fig.savefig(OUT / "fig2_protocol_detectors.png", dpi=300); plt.close(fig)
# Fig 3 calibration for the class distance
AL = R.ALPHA_GRID
fig, ax = plt.subplots(figsize=(3.6, 3.1))
ax.plot(AL, AL, "k:", lw=1, label="Nominal α")
ax.plot(AL, [np.mean([r["exchangeable_reference"]["A|class+protocol-H"][str(x)]["overall"] for r in Rs]) for x in AL], "o-", ms=3, label="Exchangeable split")
ax.plot(AL, [np.mean([r["exchangeable_reference"]["A|class+protocol-H"][str(x)]["worst"] for r in Rs]) for x in AL], "o--", ms=3, label="  worst protocol, SAFE-IoMT")
ax.plot(AL, [mean_over("A", "class", x, "known_false_unknown") for x in AL], "s-", ms=3, label="Cross-capture, overall")
ax.plot(AL, [mean_over("A", "class", x, "worst_protocol_known_false_unknown") for x in AL], "s--", ms=3, label="  worst protocol, class-conditional")
ax.plot(AL, [mean_over("A", SAFE_R, x, "worst_protocol_known_false_unknown") for x in AL], "^--", ms=3, label="  worst protocol, SAFE-IoMT")
ax.plot(AL, [mean_over("A", "class+protocol-H-W", x, "worst_protocol_known_false_unknown") for x in AL], "v--", ms=3, label="  worst protocol, shift-aware SAFE-IoMT")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Nominal α"); ax.set_ylabel("Realised false-unknown rate"); ax.legend(fontsize=5.5)
fig.tight_layout(); fig.savefig(OUT / "fig3_calibration.png", dpi=300); plt.close(fig)
# Fig cost curves: error components across alpha, class distance
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.6), sharex=True)
for ax, (k, t) in zip(axs, [("benign_to_unknown", "(a) Benign → unknown"), ("benign_to_known_attack", "(b) Benign → known attack"),
                            ("known_attack_to_unknown", "(c) Known attack → unknown"), ("unknown_recall", "(d) Unknown recall")]):
    for rule, st in [("class", "s-"), (SAFE_R, "^-"), ("protocol-quantile", "x--"), ("class+protocol-corr", "d--"), ("class+protocol-H-W", "v--")]:
        ax.plot(AL, [mean_over("A", rule, x, k) for x in AL], st, ms=2.5, lw=0.9, label=RULE_NAMES[rule])
    ax.set_xscale("log"); ax.set_title(t, fontsize=7); ax.set_xlabel("α"); ax.tick_params(labelsize=6)
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, fontsize=6, loc="lower center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.16, 1, 1)); fig.savefig(OUT / "fig_cost_curves.png", dpi=300); plt.close(fig)
print("done ->", OUT)
