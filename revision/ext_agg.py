"""Summarise the IoMT-TrafficData external validation."""
import glob, json, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
RES, OUT = sys.argv[1], sys.argv[2]
NAMES = {"AE": "Autoencoder", "A": "Class distance", "SAFE": "Entropy + distance", "RF-MSP": "RF-MSP", "IsoForest": "Isolation Forest",
         "DeepSVDD": "Deep SVDD", "Energy": "Energy", "XGB-MSP": "XGB-MSP", "U": "Entropy", "MSP": "MSP"}
RULES = ["class", "class+protocol-H", "class+protocol", "protocol-quantile", "class+protocol-corr", "class-W", "class+protocol-W", "class+protocol-H-W"]
SR = "class+protocol-H"
Rs = [json.load(open(p)) for p in sorted(glob.glob(f"{RES}/open/*_s*.json"))]
L = []
def say(*x): s = " ".join(str(v) for v in x); print(s); L.append(s)
say("runs", len(Rs), "dedup", json.dumps(json.load(open(f"{RES}/dedup_audit.json"))))
say("protocol counts test", Rs[0]["protocol_counts"]["test"], "n_test", Rs[0]["n_test"])
def m_(m, rule, a, k): return float(np.nanmean([r["methods"][m][rule][str(a)][k] for r in Rs]))
T = pd.DataFrame([dict(detector=NAMES[m], auroc=np.mean([r["methods"][m]["auroc"] for r in Rs]),
                       recall=m_(m, SR, 0.05, "unknown_recall"), benign_fa=m_(m, SR, 0.05, "benign_false_alarm"),
                       worst_class=m_(m, "class", 0.05, "worst_protocol_known_false_unknown"),
                       worst_cp=m_(m, SR, 0.05, "worst_protocol_known_false_unknown"),
                       overall_cp=m_(m, SR, 0.05, "known_false_unknown")) for m in NAMES]).sort_values("auroc", ascending=False).round(3)
say("\nEXT detectors\n" + T.to_string(index=False)); T.to_csv(f"{OUT}/ext_detectors.csv", index=False)
for f in sorted(set(r["fold"] for r in Rs)):
    say("fold", f, {NAMES[m]: round(float(np.mean([r["methods"][m]["auroc"] for r in Rs if r["fold"] == f])), 3) for m in ["A", "AE", "RF-MSP", "MSP"]})
rows = []
for a in [0.01, 0.05, 0.1]:
    for rule in RULES:
        rows.append(dict(rule=rule, alpha=a, overall=np.mean([m_(m, rule, a, "known_false_unknown") for m in NAMES]),
                         worst=np.mean([m_(m, rule, a, "worst_protocol_known_false_unknown") for m in NAMES]),
                         recall=np.mean([m_(m, rule, a, "unknown_recall") for m in NAMES]),
                         benign_unknown=np.mean([m_(m, rule, a, "benign_to_unknown") for m in NAMES])))
R = pd.DataFrame(rows).round(3); say("\nEXT rules (mean over 10 detectors)\n" + R.to_string(index=False)); R.to_csv(f"{OUT}/ext_rules.csv", index=False)
for a in [0.01, 0.05, 0.1]:
    wc = np.array([[r["methods"][m]["class"][str(a)]["worst_protocol_known_false_unknown"] for m in NAMES] for r in Rs]).mean(1)
    wp = np.array([[r["methods"][m][SR][str(a)]["worst_protocol_known_false_unknown"] for m in NAMES] for r in Rs]).mean(1)
    rc = np.array([[r["methods"][m]["class"][str(a)]["unknown_recall"] for m in NAMES] for r in Rs]).mean(1)
    rp = np.array([[r["methods"][m][SR][str(a)]["unknown_recall"] for m in NAMES] for r in Rs]).mean(1)
    say(f"EXT a={a}: worst class {wc.mean():.3f} cp {wp.mean():.3f} p={wilcoxon(wc, wp, alternative='greater').pvalue:.3g} improved {(wp < wc).sum()}/{len(wc)}; "
        f"recall class {rc.mean():.3f} cp {rp.mean():.3f} p2={wilcoxon(rp, rc).pvalue:.3g}")
per = pd.DataFrame([dict(detector=NAMES[m], wc=m_(m, "class", 0.05, "worst_protocol_known_false_unknown"),
                         wp=m_(m, SR, 0.05, "worst_protocol_known_false_unknown"),
                         improved=int(sum(r["methods"][m][SR]["0.05"]["worst_protocol_known_false_unknown"] <
                                          r["methods"][m]["class"]["0.05"]["worst_protocol_known_false_unknown"] for r in Rs))) for m in NAMES]).round(3)
say("EXT per detector worst @0.05\n" + per.to_string(index=False))
fb = [r["methods"]["A"]["fallback"]["cp-H"] for r in Rs]; say("EXT fallback A", {k: np.mean([f[k] for f in fb]) for k in fb[0]})
say("EXT LW", np.mean([r["lw_shrinkage"] for r in Rs]), "domain AUROC", np.mean([r["domain_auroc"] for r in Rs]))
say("EXT exch A|cp", {a: round(float(np.mean([r["exchangeable_reference"]["A|class+protocol-H"][str(a)]["overall"] for r in Rs])), 4) for a in [0.01, 0.05, 0.1]})
say("EXT beta", {r["fold"]: r["beta"] for r in Rs if r["seed"] == 0})
open(f"{OUT}/ext_numbers.txt", "w").write("\n".join(L))
