"""
SAFE-IoMT, revision R2 (Reviewer 1 comments 1-6): sensitivity re-runs of the open-set protocol.

Each run trains the same ten detectors as revision/revision.py for one variant, fold and seed, and stores the
per-record state (novelty scores, predicted class, protocol stratum, capture, block) of the calibration and test
sets, so that every calibration rule, test and simulation of r2_analysis.py is computed from stored files.

Variants
  base     44 features (IAT removed), exact deduplication, random 70/15/15 split per subclass  (= R1 revision run)
  feat42   as base, without the next most capture-identifying features (Rate, Srate)             (comment 2)
  neardup  as base, with near-duplicates removed within and across the training pool and test    (comment 3)
  group    as base, with a capture- and segment-disjoint train/validation/calibration split      (comment 3)
  strict   feat42 + neardup + group together

Resumable: one NPZ + one JSON per variant, fold and seed.
Usage: python r2_run.py --cache <dir with train_cap.npz, test_cap.npz> --out results_r2 --variant base
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "revision"), os.path.join(HERE, "..", "revision"), os.path.join(HERE, "..")):
    sys.path.insert(0, p)
import safe_iomt as S
import revision as R

VARIANTS = {
    "base":    dict(drop=["IAT"], neardup=False, group=False),
    "feat42":  dict(drop=["IAT", "Rate", "Srate"], neardup=False, group=False),
    "neardup": dict(drop=["IAT"], neardup=True, group=False),
    "group":   dict(drop=["IAT"], neardup=False, group=True),
    "strict":  dict(drop=["IAT", "Rate", "Srate"], neardup=True, group=True),
}
METHODS = R.METHODS
N_SEG = 20                                   # time segments per single-capture subclass in the group split


def remove_near_duplicates(D, keep, st):
    """Near-duplicate = identical after every standardised feature is rounded to 0.01 SD (Section 3.1).
    Keeps the first record of each near-duplicate group in the training pool and in the test sample, and removes
    test records that have a near-duplicate in the training pool."""
    tr, te = D["train"], D["test"]
    prep = S.Prep().fit(tr["X"][:, keep])
    ntr = R.row_keys(np.round(prep.transform(tr["X"][:, keep]), 2))
    nte = R.row_keys(np.round(prep.transform(te["X"][:, keep]), 2))
    ktr = ~pd.Series(ntr).duplicated().to_numpy()
    first_te = ~pd.Series(nte).duplicated().to_numpy(); in_tr = np.isin(nte, ntr)
    kte = first_te & ~in_tr
    st.update(neardup_train_removed=int((~ktr).sum()), neardup_test_removed_within=int((~first_te).sum()),
              neardup_test_removed_vs_train=int((first_te & in_tr).sum()),
              train_pool_rows_after_neardup=int(ktr.sum()), test_rows_after_neardup=int(kte.sum()),
              test_family_after_neardup=pd.Series(te["family"][kte]).value_counts().to_dict(),
              test_capture_after_neardup=pd.Series(te["capture"][kte]).value_counts().to_dict())
    def sub(d, m):
        n = len(m); return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in d.items()}
    D2 = {"train": sub(tr, ktr), "test": sub(te, kte)}
    cap = D2["test"]["capture"]; cl = np.empty(len(cap), dtype=np.int64); nxt = 0     # rebuild bootstrap blocks
    for c in np.unique(cap):
        m = np.where(cap == c)[0]; cl[m] = nxt + np.arange(len(m)) // R.BLOCK; nxt = cl[m].max() + 1
    D2["test"]["cluster"] = cl; st["n_clusters_after_neardup"] = int(nxt)
    return D2


def split_pool(tr, idx, seed, group):
    """Random per-record 70/15/15 split per subclass (as in the manuscript), or a group-disjoint split:
    subclasses with several capture files are split by capture file (one for validation, one for calibration,
    the rest for training); single-capture subclasses are split into N_SEG contiguous time segments (14/3/3)."""
    rng = np.random.default_rng(1000 + seed); part = np.empty(len(idx), dtype="<U5"); info = {}
    for s in np.unique(tr["subclass"][idx]):
        m = np.where(tr["subclass"][idx] == s)[0]
        if not group:
            m = rng.permutation(m); n = len(m)
            part[m[:int(.70 * n)]] = "train"; part[m[int(.70 * n):int(.85 * n)]] = "val"; part[m[int(.85 * n):]] = "cal"
            continue
        caps = np.unique(tr["capture"][idx][m])
        if len(caps) >= 3:
            order = rng.permutation(caps); lab = {order[0]: "val", order[1]: "cal"}
            part[m] = np.array([lab.get(c, "train") for c in tr["capture"][idx][m]])
            info[str(s)] = dict(unit="capture", val=str(order[0]), cal=str(order[1]), n_units=int(len(caps)))
        else:
            seg = (np.arange(len(m)) * N_SEG) // len(m)                      # m is in file (time) order
            order = rng.permutation(N_SEG); lab = np.array(["train"] * N_SEG, dtype="<U5")
            lab[order[:3]] = "val"; lab[order[3:6]] = "cal"; part[m] = lab[seg]
            info[str(s)] = dict(unit="segment", val=sorted(order[:3].tolist()), cal=sorted(order[3:6].tolist()), n_units=N_SEG)
    return {p: idx[part == p] for p in ["train", "val", "cal"]}, info


def job(variant, fold, seed, D, cfg, out, keep):
    from sklearn.ensemble import RandomForestClassifier, IsolationForest
    import xgboost as xgb
    V = VARIANTS[variant]; tr, te = D["train"], D["test"]; cols = list(tr["cols"])
    unk_f = S.FOLDS[fold]; classes = [f for f in S.FAMILIES if f not in unk_f]; k = len(classes)
    idx = np.where(~np.isin(tr["family"], unk_f))[0]
    I, split_info = split_pool(tr, idx, seed, V["group"])
    prep = S.Prep().fit(tr["X"][I["train"]][:, keep])
    X = {p: prep.transform(tr["X"][I[p]][:, keep]) for p in I}
    cmap = {c: i for i, c in enumerate(classes)}
    y = {p: np.array([cmap[f] for f in tr["family"][I[p]]]) for p in I}
    g = {p: S.proto_group(tr["X"][I[p]], cols) for p in I}
    Xte = prep.transform(te["X"][:, keep]); gte = S.proto_group(te["X"], cols)
    ytrue = np.where(np.isin(te["family"], unk_f), "UNKNOWN", te["family"])

    bf = out / f"beta_{fold}.json"
    if bf.exists(): beta = json.load(open(bf))["beta"]
    else:
        beta, proxy = R.select_beta_logged(X, y, classes, cfg); S.save_json(dict(beta=beta, proxy_auroc_by_beta=proxy), bf)

    net, valf1, ep = S.train_mlp(X["train"], y["train"], X["val"], y["val"], k, seed, cfg)
    L = {p: S.mlp_forward(net, X[p]) for p in X}; Lte, Zte = S.mlp_forward(net, Xte)
    P = {p: S.softmax(L[p][0]) for p in L}; Pte = S.softmax(Lte)
    maha = R.ClassMahaLW().fit(L["train"][1], y["train"], range(k), seed=seed)
    def scores(Pm, Lm, Zm):
        return dict(U=S.entropy_norm(Pm), A=maha.score(Zm), MSP=1 - Pm.max(1),
                    Energy=-np.log(np.exp(Lm - Lm.max(1, keepdims=True)).sum(1)) - Lm.max(1))
    Sc = {p: scores(P[p], L[p][0], L[p][1]) for p in ["val", "cal"]}; Ste = scores(Pte, Lte, Zte)
    nU, nA = S.Robust().fit(Sc["val"]["U"]), S.Robust().fit(Sc["val"]["A"])
    for d_ in (Sc["cal"], Ste):
        d_["SAFE"] = beta * nU(d_["U"]) + (1 - beta) * nA(d_["A"]); d_["U"] = nU(d_["U"]); d_["A"] = nA(d_["A"])
    ae = S.train_ae(X["train"], X["val"], seed, cfg)
    Sc["cal"]["AE"] = S.ae_score(ae, X["cal"]); Ste["AE"] = S.ae_score(ae, Xte)
    sv = S.train_svdd(X["train"], X["val"], seed, cfg)
    Sc["cal"]["DeepSVDD"] = S.svdd_score(sv, X["cal"]); Ste["DeepSVDD"] = S.svdd_score(sv, Xte)
    rs = np.random.default_rng(seed); sub = rs.choice(len(X["train"]), min(100000, len(X["train"])), replace=False)
    iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(X["train"][sub])
    Sc["cal"]["IsoForest"] = -iso.score_samples(X["cal"]); Ste["IsoForest"] = -iso.score_samples(Xte)
    rf = RandomForestClassifier(100, n_jobs=-1, random_state=seed).fit(X["train"], y["train"])
    xg = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist",
                           n_jobs=-1, random_state=seed).fit(X["train"], y["train"])
    preds = {"mlp": (P["cal"].argmax(1), Pte.argmax(1))}
    for nm, key, m in [("RF-MSP", "rf", rf), ("XGB-MSP", "xgb", xg)]:
        pc, pt = m.predict_proba(X["cal"]), m.predict_proba(Xte)
        preds[key] = (pc.argmax(1), pt.argmax(1)); Sc["cal"][nm] = 1 - pc.max(1); Ste[nm] = 1 - pt.max(1)
    np.savez_compressed(
        out / f"state_{fold}_s{seed}.npz", classes=np.array(classes), methods=np.array(METHODS),
        cal_scores=np.stack([Sc["cal"][m] for m in METHODS], 1).astype(np.float32),
        test_scores=np.stack([Ste[m] for m in METHODS], 1).astype(np.float32),
        cal_y=y["cal"].astype(np.int8), cal_proto=g["cal"], cal_capture=tr["capture"][I["cal"]],
        cal_index=I["cal"].astype(np.int32), train_index=I["train"].astype(np.int32), val_index=I["val"].astype(np.int32),
        test_ytrue=ytrue, test_proto=gte, test_capture=te["capture"], test_cluster=te["cluster"].astype(np.int32),
        **{f"cal_pred_{k_}": v[0].astype(np.int8) for k_, v in preds.items()},
        **{f"test_pred_{k_}": v[1].astype(np.int8) for k_, v in preds.items()})
    return dict(variant=variant, fold=fold, seed=seed, unknown=unk_f, known=classes, beta=beta, n_features=len(keep),
                mlp_val_macro_f1=valf1, mlp_epochs=ep, lw_shrinkage=maha.shrinkage, split=split_info,
                n_train=int(len(I["train"])), n_val=int(len(I["val"])), n_cal=int(len(I["cal"])), n_test=int(len(ytrue)),
                backend=S.BACKEND)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--out", default="results_r2")
    ap.add_argument("--variant", required=True, choices=list(VARIANTS)); ap.add_argument("--folds", default=None)
    ap.add_argument("--seeds", default=None); ap.add_argument("--max_minutes", type=float, default=1e9)
    a = ap.parse_args(); cfg = S.CFG; t_start = time.time()
    out = Path(a.out) / a.variant; out.mkdir(parents=True, exist_ok=True); S.LOG = str(out / "run_log.txt")
    S.log("=" * 60); S.log("R2 run", vars(a), "backend", S.BACKEND)
    D = {"train": dict(np.load(Path(a.cache) / "train_cap.npz")), "test": dict(np.load(Path(a.cache) / "test_cap.npz"))}
    V = VARIANTS[a.variant]; cols = list(D["train"]["cols"]); keep = [i for i, c in enumerate(cols) if c not in V["drop"]]
    D, st = R.dedup_data(D, keep); st["variant"] = a.variant; st["dropped_features"] = V["drop"]
    if V["neardup"]: D = remove_near_duplicates(D, keep, st)
    S.save_json(st, out / "dedup_audit.json"); S.log("data:", {k: v for k, v in st.items() if not isinstance(v, dict)})
    folds = a.folds.split(",") if a.folds else list(S.FOLDS)
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else cfg["seeds"]
    for seed in seeds:
        for fold in folds:
            jf = out / f"{fold}_s{seed}.json"
            if jf.exists(): continue
            if (time.time() - t_start) / 60 > a.max_minutes: S.log("time budget reached; re-run to continue"); return
            t0 = time.time(); S.log(f"variant={a.variant} fold={fold} seed={seed}")
            r = job(a.variant, fold, seed, D, cfg, out, keep); r["seconds"] = time.time() - t0; S.save_json(r, jf)
            S.log(f"  done in {r['seconds']:.0f}s (val macro-F1 {r['mlp_val_macro_f1']:.3f})")
    S.log("ALL DONE")


if __name__ == "__main__":
    main()
