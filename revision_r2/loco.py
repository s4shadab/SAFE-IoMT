"""R2 comment 2: leave-one-capture-out check. A six-class Random Forest is trained on the training sample without
one capture file and scored on that capture (40 captures of the 8 subclasses that have 4 or 8 capture files).
Feature sets: all 45; 44 (without IAT); 42 (without IAT, Rate, Srate). Usage: python loco.py --cache <dir> --out <dir>"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
tr = dict(np.load(Path(a.cache) / "train_cap.npz")); cols = list(tr["cols"]); rng = np.random.default_rng(0)
keep = []
for c in np.unique(tr["capture"]):
    m = np.where(tr["capture"] == c)[0]; k = 20000 if c == "Benign" else 2000
    keep.append(m if len(m) <= k else np.sort(rng.choice(m, k, replace=False)))
keep = np.concatenate(keep); X = np.nan_to_num(tr["X"][keep], posinf=0, neginf=0); fam = tr["family"][keep]
cap = tr["capture"][keep]; sub = tr["subclass"][keep]
sets = {"45": list(range(45)), "44": [i for i, c in enumerate(cols) if c != "IAT"],
        "42": [i for i, c in enumerate(cols) if c not in ("IAT", "Rate", "Srate")]}
multi = [c for c in np.unique(cap) if (np.unique(cap[sub == sub[cap == c][0]]).size >= 2)]
rows = []
for c in multi:
    te = cap == c; r = dict(capture=c, subclass=str(sub[te][0]), n=int(te.sum()))
    for nm, f in sets.items():
        m = RandomForestClassifier(50, n_jobs=-1, random_state=0).fit(X[~te][:, f], fam[~te])
        r[f"acc_{nm}"] = float((m.predict(X[te][:, f]) == fam[te]).mean())
    rows.append(r); print(r, flush=True)
d = pd.DataFrame(rows); d.to_csv(out / "loco.csv", index=False)
print(d.groupby("subclass")[["acc_45", "acc_44", "acc_42"]].mean().round(3)); print(d[["acc_45", "acc_44", "acc_42"]].mean())
