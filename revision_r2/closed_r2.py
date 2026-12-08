"""R2, Reviewer 1 comment 2: closed-set six-class result with the 42-feature set (IAT, Rate and Srate removed).
Derived from revision/closed_rev.py; only the feature set differs.

Models are trained exactly as in safe_iomt.stage_closed (same training sample, seeds and hyper-parameters) and
evaluated on (i) all 1,614,182 official test records and (ii) the deduplicated test split: exact duplicates
(identical feature vector and 19-class label) removed within the test split, and test records identical to a
training-sample record removed. The 'all' feature set is deduplicated on its 45 features, the 'clean' set on 44.
Usage: python closed_rev.py --data <folder with test/> --cache <dir with train_cap.npz> --out results_rev
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
import safe_iomt as S
from revision import row_keys

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--out", default="results_rev")
ap.add_argument("--models", default="RF,XGB"); ap.add_argument("--quick", action="store_true")
a = ap.parse_args(); out = Path(a.out); (out / "closed").mkdir(parents=True, exist_ok=True); S.LOG = str(out / "run_log_closed.txt")
tr = dict(np.load(Path(a.cache) / "train_cap.npz"))
te = S.load_split(a.data, "test", None, out / "test_full.npz")
if a.quick:
    r = np.random.default_rng(0); m = np.sort(r.choice(len(te["X"]), 50000, replace=False))
    te = {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(te["X"]) else v) for k, v in te.items()}
    m = np.sort(r.choice(len(tr["X"]), 30000, replace=False))
    tr = {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(tr["X"]) else v) for k, v in tr.items()}
cols = list(tr["cols"]); audit = {}
masks = {}
for featset in ["clean42"]:
    keep = [i for i, c in enumerate(cols) if c not in ("IAT", "Rate", "Srate")]
    kte = row_keys(te["X"][:, keep], te["subclass"]); ktr = row_keys(tr["X"][:, keep], tr["subclass"])
    first = ~pd.Series(kte).duplicated().to_numpy(); intr = np.isin(kte, ktr)
    masks[featset] = first & ~intr
    audit[featset] = dict(n_test=int(len(kte)), exact_duplicates_within_test=int((~first).sum()),
                          identical_to_training_sample=int(intr.sum()), n_test_dedup=int(masks[featset].sum()),
                          family_dedup=pd.Series(te["family"][masks[featset]]).value_counts().to_dict(),
                          duplicates_by_family={f: int((~first & (te["family"] == f)).sum()) for f in S.FAMILIES})
S.save_json(audit, out / "closed42_dedup_audit.json"); S.log("closed dedup audit", audit)

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import xgboost as xgb
for featset in ["clean42"]:
    keep = [i for i, c in enumerate(cols) if c not in ("IAT", "Rate", "Srate")]
    prep = S.Prep().fit(tr["X"][:, keep]); Xtr = prep.transform(tr["X"][:, keep]); Xte = prep.transform(te["X"][:, keep])
    Ytr, Yte = S.label_tasks(tr["family"], tr["subclass"]), S.label_tasks(te["family"], te["subclass"])
    for task in ["2class", "6class", "19class"]:
        if task != "6class": continue
        classes = np.unique(Ytr[task]); ytr = np.searchsorted(classes, Ytr[task]); yte = np.searchsorted(classes, Yte[task])
        for model in a.models.split(","):
            for seed in ([0] if model == "LR" else S.CFG["closed_seeds"]):
                jf = out / "closed" / f"{featset}_{task}_{model}_s{seed}.json"
                if jf.exists(): continue
                t0 = time.time()
                if model == "LR": m = LogisticRegression(max_iter=300, n_jobs=-1).fit(Xtr, ytr)
                elif model == "RF": m = RandomForestClassifier(100, n_jobs=-1, random_state=seed).fit(Xtr, ytr)
                else:
                    # XGBoost without row/column subsampling is deterministic, so seeds 1-2 reproduce seed 0 exactly
                    # (verified on the released closed-set results); the seed-0 predictions are reused for them.
                    ck = out / "closed" / f"_xgb_{featset}_{task}_pred.npy"
                    if ck.exists(): pr = np.load(ck)
                    else:
                        m = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist",
                                              n_jobs=-1, random_state=seed).fit(Xtr, ytr)
                        pr = m.predict(Xte); np.save(ck, pr)
                if model != "XGB": pr = m.predict(Xte)
                res = dict(featset=featset, task=task, model=model, seed=seed, seconds=time.time() - t0)
                for nm, mk in [("full", np.ones(len(yte), bool)), ("dedup", masks[featset])]:
                    p, r_, f, _ = precision_recall_fscore_support(yte[mk], pr[mk], average="macro", zero_division=0)
                    res[nm] = dict(n=int(mk.sum()), accuracy=float(accuracy_score(yte[mk], pr[mk])), macro_precision=float(p),
                                   macro_recall=float(r_), macro_f1=float(f))
                    if task == "6class":
                        res[nm]["confusion"] = confusion_matrix(yte[mk], pr[mk], labels=range(len(classes))).tolist()
                        res[nm]["classes"] = classes.tolist()
                S.save_json(res, jf)
                S.log(f"closed {featset} {task} {model} s{seed}: full acc={res['full']['accuracy']:.4f} "
                      f"dedup acc={res['dedup']['accuracy']:.4f} F1={res['dedup']['macro_f1']:.4f}")
S.log("closed ALL DONE")
