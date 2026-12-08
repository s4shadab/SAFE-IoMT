"""
R2, Reviewer 1 comment 2: per-feature capture-ID audit of all 45 CICIoMT2024 features.

For every feature in isolation (depth-6 decision tree, as in the family-level audit of Section 3.1):
  (A) within-subclass capture identification: among the training captures of the same attack subclass
      (8 subclasses with 4 or 8 capture files), predict the capture file. Class is constant inside each task, so any
      skill is capture identity. Metric: macro-F1, averaged over subclasses; compared with chance (1/k) and with a
      permutation null (capture labels permuted within the subclass).
  (B) train-capture versus test-capture discrimination inside each of the 19 subclasses. Metric: AUROC, averaged
      over subclasses; permutation null (split labels permuted within the subclass).
Each task uses a 50/50 split in blocks of 200 consecutive records, so neighbouring records never straddle the split.
Usage: python capture_audit.py --cache <dir> --out <dir>
"""
import argparse, json, sys, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, roc_auc_score

CAP = 4000          # records per capture per task
NPERM = 20
BLOCK = 200


def block_split(n, rng):
    b = np.arange(n) // max(1, min(BLOCK, n // 10))
    return rng.permutation(b.max() + 1)[b] % 2 == 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr = dict(np.load(Path(a.cache) / "train_cap.npz")); te = dict(np.load(Path(a.cache) / "test_cap.npz"))
    cols = list(tr["cols"]); rng = np.random.default_rng(0)
    clean = lambda X: np.nan_to_num(X, posinf=0, neginf=0)
    # ---------------- task construction
    tasksA, tasksB = [], []
    for s in np.unique(tr["subclass"]):
        caps = np.unique(tr["capture"][tr["subclass"] == s])
        if len(caps) >= 2:
            X, y = [], []
            for i, c in enumerate(caps):
                m = np.where(tr["capture"] == c)[0][:CAP]; X.append(clean(tr["X"][m])); y += [i] * len(m)
            X = np.vstack(X); y = np.array(y)
            sp = np.concatenate([block_split(int((y == i).sum()), rng) for i in range(len(caps))])
            tasksA.append((s, X, y, sp, len(caps)))
        mt = np.where(tr["subclass"] == s)[0]; me = np.where(te["subclass"] == s)[0]
        n = min(len(mt), len(me), 4 * CAP)
        mt = np.sort(rng.choice(mt, n, replace=False)); me = np.sort(rng.choice(me, n, replace=False))
        X = np.vstack([clean(tr["X"][mt]), clean(te["X"][me])]); y = np.r_[np.zeros(n, int), np.ones(n, int)]
        sp = np.r_[block_split(n, rng), block_split(n, rng)]
        tasksB.append((s, X, y, sp, 2))

    def scoreA(x, y, sp):
        m = DecisionTreeClassifier(max_depth=6, random_state=0).fit(x[sp], y[sp])
        return f1_score(y[~sp], m.predict(x[~sp]), average="macro")
    def scoreB(x, y, sp):
        m = DecisionTreeClassifier(max_depth=6, random_state=0).fit(x[sp], y[sp])
        return roc_auc_score(y[~sp], m.predict_proba(x[~sp])[:, 1])
    rows = []
    for j, c in enumerate(cols):
        r = dict(feature=c)
        a_obs = [scoreA(X[:, j:j + 1], y, sp) for _, X, y, sp, _ in tasksA]
        b_obs = [scoreB(X[:, j:j + 1], y, sp) for _, X, y, sp, _ in tasksB]
        prng = np.random.default_rng(100 + j); a_null, b_null = [], []
        for _ in range(NPERM):
            a_null.append(np.mean([scoreA(X[:, j:j + 1], prng.permutation(y), sp) for _, X, y, sp, _ in tasksA]))
            b_null.append(np.mean([scoreB(X[:, j:j + 1], prng.permutation(y), sp) for _, X, y, sp, _ in tasksB]))
        r.update(capture_macroF1_mean=float(np.mean(a_obs)), capture_macroF1_max=float(np.max(a_obs)),
                 capture_macroF1_perm_mean=float(np.mean(a_null)), capture_macroF1_perm_max=float(np.max(a_null)),
                 capture_macroF1_perm_p=float((1 + sum(v >= np.mean(a_obs) for v in a_null)) / (NPERM + 1)),
                 traintest_auc_mean=float(np.mean(b_obs)), traintest_auc_max=float(np.max(b_obs)),
                 traintest_auc_n_ge_0p9=int(sum(v >= 0.9 for v in b_obs)),
                 traintest_auc_perm_mean=float(np.mean(b_null)), traintest_auc_perm_max=float(np.max(b_null)),
                 traintest_auc_perm_p=float((1 + sum(v >= np.mean(b_obs) for v in b_null)) / (NPERM + 1)),
                 per_subclass_capture_macroF1={t[0]: float(v) for t, v in zip(tasksA, a_obs)},
                 per_subclass_traintest_auc={t[0]: float(v) for t, v in zip(tasksB, b_obs)})
        rows.append(r); print(f"{c:16s} capF1={r['capture_macroF1_mean']:.3f} (null {r['capture_macroF1_perm_mean']:.3f}) "
                              f"ttAUC={r['traintest_auc_mean']:.3f} (null {r['traintest_auc_perm_mean']:.3f}) n>=.9: {r['traintest_auc_n_ge_0p9']}", flush=True)
    chance = float(np.mean([1 / t[4] for t in tasksA]))
    json.dump(dict(chance_capture_macroF1=chance, n_tasks_A=len(tasksA), n_tasks_B=len(tasksB), cap=CAP, nperm=NPERM,
                   features=rows), open(out / "capture_audit.json", "w"), indent=1)
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, dict)} for r in rows]).to_csv(out / "capture_audit.csv", index=False)


if __name__ == "__main__":
    main()
