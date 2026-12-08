"""Reproduce the manuscript's result tables (Tables 3-6) and in-text statistics from a finished results folder.

Usage: python scripts/paper_tables.py --results results --out paper_tables
Writes CSV files plus paper_numbers.txt with every value quoted in the text.
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results"); ap.add_argument("--out", default="paper_tables")
a = ap.parse_args(); RES, OUT = a.results, a.out
os.makedirs(OUT, exist_ok=True)

METHODS = {"AE": "Autoencoder", "A": "Class distance (default)", "SAFE": "Entropy + distance", "RF-MSP": "RF-MSP",
           "IsoForest": "Isolation Forest", "DeepSVDD": "Deep SVDD", "Energy": "Energy", "XGB-MSP": "XGB-MSP",
           "U": "Entropy", "MSP": "MSP"}
MECH = ["MQTT", "Recon", "Spoofing", "TCPIP-Flood"]          # mechanism-distinct holdouts
ALPHA_GRID = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]

R = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RES, "open", "*.json")))
     if not os.path.basename(p).lower().startswith("beta_")]
R = [r for r in R if "methods" in r]
F = pd.read_csv(os.path.join(RES, "tables", "open_all_runs.csv"))
lines = []
def say(*x):
    s = " ".join(str(v) for v in x); print(s); lines.append(s)

def grid(m, rule, a, key, folds=None):
    return float(np.mean([r["methods"][m][f"{rule}@grid"][str(a)][key] for r in R if folds is None or r["fold"] in folds]))

# ---- Table 3 (this study's rows): closed-set accuracy / macro-F1 on the full official test split
C = pd.read_csv(os.path.join(RES, "tables", "closed_set.csv"))
t2 = C.pivot_table(index=["model", "featset"], columns="task", values=["accuracy_mean", "macro_f1_mean"]).round(4)
t2.to_csv(os.path.join(OUT, "table3_closed_set_this_study.csv")); say("Table 3 (this study)\n", t2.to_string())

# ---- Table 4: detection on mechanism-distinct holdouts, operating metrics at alpha=0.05 with class x protocol calibration
s = F[(F.rule == "class+protocol") & (F.alpha == 0.05) & F.fold.isin(MECH)]
t3 = s.groupby("method")[["auroc", "auprc", "tpr5_benign", "unknown_recall", "benign_false_alarm", "openset_macro_f1"]].mean()
t3 = t3.loc[[m for m in METHODS if m in t3.index]].rename(index=METHODS).sort_values("auroc", ascending=False).round(3)
t3.to_csv(os.path.join(OUT, "table4_mechanism_distinct.csv")); say("\nTable 4\n", t3.to_string())

# ---- Table 5: calibration rule, mean over the ten detectors (six folds x five seeds)
rows = []
for alpha in [0.01, 0.05, 0.1]:
    for rule, name in [("class", "Class-conditional"), ("class+protocol", "Class x protocol (SAFE-IoMT)")]:
        rows.append(dict(rule=name, alpha=alpha,
                         overall_false_unknown=np.mean([grid(m, rule, alpha, "known_false_unknown") for m in METHODS]),
                         worst_protocol_false_unknown=np.mean([grid(m, rule, alpha, "worst_protocol_known_false_unknown") for m in METHODS]),
                         unknown_recall=np.mean([grid(m, rule, alpha, "unknown_recall") for m in METHODS])))
t4 = pd.DataFrame(rows).round(3); t4.to_csv(os.path.join(OUT, "table5_calibration_rule.csv"), index=False)
say("\nTable 5\n", t4.to_string(index=False))
per = pd.DataFrame([dict(detector=METHODS[m],
                         worst_class=grid(m, "class", 0.05, "worst_protocol_known_false_unknown"),
                         worst_class_x_protocol=grid(m, "class+protocol", 0.05, "worst_protocol_known_false_unknown")) for m in METHODS]).round(3)
per.to_csv(os.path.join(OUT, "figure2_values.csv"), index=False); say("\nFigure 2 values (alpha=0.05)\n", per.to_string(index=False))

# ---- Table 6: computational cost
E = json.load(open(os.path.join(RES, "efficiency.json")))
t5 = pd.DataFrame({k: v for k, v in E.items() if isinstance(v, dict)}).T
t5.to_csv(os.path.join(OUT, "table6_efficiency.csv")); say("\nTable 6\n", t5.to_string())

# ---- in-text statistics
A = json.load(open(os.path.join(RES, "audit.json")))
say("\nAudit: train rows", A["train"]["rows_full_total"], "| test rows", A["test"]["rows_full_total"],
    "| test duplicates", A["test"]["duplicate_rows"], "| constant", A["constant_features_train"])
say("Single-feature six-class macro-F1 (top 3):", list(A["single_feature_macroF1_6class"].items())[:3])
say("IAT training medians by family:", {k: v["p50"] for k, v in A["IAT_summary_by_family_train"].items()})
dd = F[F.fold.isin(["DDoS", "DoS"]) & (F.rule == "class") & (F.alpha == 0.05)].groupby(["fold", "method"]).auroc.mean()
say("DDoS/DoS folds, range of detector mean AUROC:", round(dd.min(), 3), "-", round(dd.max(), 3))
ab = F[(F.method == "AB") & (F.alpha == 0.01)]
say("Benign-reference rule @0.01: known attacks flagged unknown", round(ab.known_attack_false_unknown.mean(), 3),
    "| open-set macro-F1", round(ab.openset_macro_f1.mean(), 3))
say("Class distance, realised overall false-unknown (class rule):", [round(grid("A", "class", x, "known_false_unknown"), 4) for x in ALPHA_GRID])
say("Class distance, worst protocol (class rule):", [round(grid("A", "class", x, "worst_protocol_known_false_unknown"), 3) for x in ALPHA_GRID])
say("Class distance, worst protocol (class x protocol):", [round(grid("A", "class+protocol", x, "worst_protocol_known_false_unknown"), 3) for x in ALPHA_GRID])
say("Exchangeable reference:", [round(float(np.mean([r["exchangeable_reference"][str(x)] for r in R])), 4) for x in ALPHA_GRID])
say("Selected beta per fold:", {r["fold"]: r["beta"] for r in R if r["seed"] == 0})
B = json.load(open(os.path.join(RES, "tables", "paired_bootstrap_auroc.json")))
say("Entropy+distance minus class distance, AUROC:", B["A"])
open(os.path.join(OUT, "paper_numbers.txt"), "w", encoding="utf-8").write("\n".join(lines))
print("\nWritten to", OUT)
