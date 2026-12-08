"""Per-capture-file IAT distribution (reviewer 2, comment 7). Uses the cached training and open-set test samples."""
import sys, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import safe_iomt as S
C, OUT = sys.argv[1], sys.argv[2]
MK = {"Benign": "o", "DDoS": "s", "DoS": "^", "MQTT": "D", "Recon": "v", "Spoofing": "P"}
FAMC = {"Benign": "#2a7fbe", "DDoS": "#d1495b", "DoS": "#edae49", "MQTT": "#66a182", "Recon": "#8d6cab", "Spoofing": "#555555"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
rows = []
fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.6), gridspec_kw=dict(height_ratios=[51, 21]))
for ax, split in zip(axs, ["train", "test"]):
    d = dict(np.load(f"{C}/{split}_cap.npz")); j = list(d["cols"]).index("IAT")
    caps = sorted(np.unique(d["capture"]), key=lambda c: (S.FAMILIES.index(d["family"][d["capture"] == c][0]), c))
    for i, c in enumerate(caps):
        m = d["capture"] == c; v = d["X"][m, j]; fam = d["family"][m][0]
        q = np.percentile(v, [5, 25, 50, 75, 95])
        rows.append(dict(split=split, capture=c, family=fam, n=int(m.sum()), p5=q[0], p25=q[1], median=q[2], p75=q[3], p95=q[4]))
        ax.plot([q[1]/1e8, q[3]/1e8], [i, i], color=FAMC[fam], lw=2.2)
        ax.plot(q[2]/1e8, i, MK[fam], color="white", mec=FAMC[fam], ms=3.2, mew=0.8)
    ax.set_yticks(range(len(caps))); ax.set_yticklabels(caps, fontsize=4.2); ax.invert_yaxis()
    ax.set_xlim(-0.05, 1.85)
    ax.set_title("Training captures" if split == "train" else "Test captures", fontsize=7.5, loc="left")
    ax.grid(axis="x", lw=0.3, alpha=0.5)
axs[1].set_xlabel("IAT (×10⁸)")
h = [plt.Line2D([], [], color=c, lw=2.2, marker=MK[f], mfc="white", label=f) for f, c in FAMC.items()]
axs[0].legend(handles=h, fontsize=5.5, loc="lower left", ncol=6, frameon=False, bbox_to_anchor=(0, 1.06))
fig.tight_layout(); fig.savefig(f"{OUT}/fig_iat_per_capture.png", dpi=300); plt.close(fig)
pd.DataFrame(rows).to_csv(f"{OUT}/iat_per_capture.csv", index=False)
print(pd.DataFrame(rows).groupby(["split", "family"])["median"].describe()[["count", "min", "50%", "max"]])
