"""Reproduce manuscript Figures 1-3 from a finished results folder.

Usage: python scripts/make_figures.py --results results --out figures
"""
import argparse, json, glob, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); ap.add_argument("--out", default="figures")
a = ap.parse_args(); R0, OUT = a.results, a.out; os.makedirs(OUT, exist_ok=True)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "lines.linewidth": 2})

R = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(R0, "open", "*.json"))) if not os.path.basename(p).lower().startswith("beta_")]
R = [r for r in R if "methods" in r]
ALPHA = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
NAMES = {"A": "Class distance", "SAFE": "Entropy+distance", "U": "Entropy", "MSP": "MSP", "Energy": "Energy",
         "AE": "Autoencoder", "DeepSVDD": "Deep SVDD", "IsoForest": "Isolation Forest", "RF-MSP": "RF-MSP", "XGB-MSP": "XGB-MSP"}

# ---- Figure 1: worst-protocol false-unknown rate, class vs class x protocol, alpha=0.05, every detector
def g(m, rule, key, a=0.05): return np.mean([r["methods"][m][f"{rule}@grid"][str(a)][key] for r in R])
rows = [(NAMES[m], g(m, "class", "worst_protocol_known_false_unknown"), g(m, "class+protocol", "worst_protocol_known_false_unknown")) for m in NAMES]
rows.sort(key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(3.5, 3.4))
for i, (n, a, b) in enumerate(rows):
    ax.plot([b, a], [i, i], color=GRID, lw=3, solid_capstyle="round", zorder=1)
ax.scatter([r[1] for r in rows], range(len(rows)), s=30, color=C[1], marker="s", zorder=3, label="Class-conditional", edgecolor="white", linewidth=1)
ax.scatter([r[2] for r in rows], range(len(rows)), s=34, color=C[0], marker="o", zorder=3, label="Class × protocol (SAFE-IoMT)", edgecolor="white", linewidth=1)
ax.axvline(0.05, color=INK2, ls=":", lw=1); ax.text(0.052, len(rows) - 0.4, "α = 0.05", color=INK2, fontsize=7)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.grid(axis="y", visible=False)
ax.set_xlabel("Worst-protocol false-unknown rate"); ax.set_xlim(0, 0.65)
ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, fontsize=6.5, handletextpad=0.2, columnspacing=0.8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_protocol_detectors.png", dpi=300); plt.close(fig)

# ---- Figure 2: realized rate vs nominal alpha for the class-distance score
def curve(m, rule, key): return [np.mean([r["methods"][m][f"{rule}@grid"][str(a)][key] for r in R]) for a in ALPHA]
ex = [np.mean([r["exchangeable_reference"][str(a)] for r in R]) for a in ALPHA]
fig, ax = plt.subplots(figsize=(3.5, 3.0))
ax.plot(ALPHA, ALPHA, color=INK2, ls=":", lw=1, label="Nominal α")
ax.plot(ALPHA, ex, color=C[2], marker="D", ms=4, label="Exchangeable split")
ax.plot(ALPHA, curve("A", "class", "known_false_unknown"), color=C[3], marker="^", ms=4, label="Cross-capture, overall")
ax.plot(ALPHA, curve("A", "class", "worst_protocol_known_false_unknown"), color=C[1], marker="s", ms=4, ls="--", label="Worst protocol, class-conditional")
ax.plot(ALPHA, curve("A", "class+protocol", "worst_protocol_known_false_unknown"), color=C[0], marker="o", ms=4, label="Worst protocol, class × protocol")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Nominal α"); ax.set_ylabel("Realized false-unknown rate")
ax.legend(fontsize=6.5, loc="upper left"); fig.tight_layout(); fig.savefig(f"{OUT}/fig3_calibration.png", dpi=300); plt.close(fig)

# ---- Figure 3: ROC curves, mechanism-distinct holdouts (seed 0)
folds = [("MQTT", "MQTT held out"), ("Recon", "Recon held out"), ("Spoofing", "Spoofing held out"), ("TCPIP-Flood", "TCP/IP floods held out")]
meth = [("A", "Class distance", "-"), ("AE", "Autoencoder", "--"), ("IsoForest", "Isolation Forest", "-."), ("Energy", "Energy", ":"), ("MSP", "MSP", (0, (1, 1)))]
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True, sharey=True)
for ax, (f, t) in zip(axs.flat, folds):
    z = np.load(os.path.join(R0, "open", f"scores_{f}_s0.npz"))
    for k, (m, lab, ls) in enumerate(meth):
        fpr, tpr, _ = roc_curve(z["is_unk"], z[m]); auc = roc_auc_score(z["is_unk"], z[m])
        ax.plot(fpr, tpr, color=C[k], ls=ls, lw=1.6, label=f"{lab} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], color=GRID, lw=1)
    ax.set_title(t, fontsize=8.5, color=INK, loc="left"); ax.legend(fontsize=6.3, loc="lower right")
for ax in axs[1]: ax.set_xlabel("False-positive rate (known traffic)")
for ax in axs[:, 0]: ax.set_ylabel("True-positive rate (unknown)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_roc.png", dpi=300); plt.close(fig)
print("Figures written to", OUT)
