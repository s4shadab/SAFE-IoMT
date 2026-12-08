"""
SAFE-IoMT revision analyses (reviewer requests, UBJBAS-D-26-00023).

Re-runs the open-set protocol of safe_iomt.py on DEDUPLICATED data and adds:
  * duplicate / near-duplicate audit within and across splits                    (R1.2, R2.3)
  * capture- and block-level (group-aware) bootstrap counts                      (R1.2, R1.4)
  * per-stratum and per-capture empirical false-unknown violations, fallback use (R1.1, R2.2, R2.5)
  * error decomposition (a) benign->unknown (b) benign->known attack
    (c) known attack->unknown (d) unknown recall, per protocol and per class      (R1.4)
  * baselines: per-protocol quantile thresholds, class-conditional conformal with
    per-protocol threshold correction, drift-aware (weighted) conformal, and
    shift-aware SAFE-IoMT (weighted class x protocol)                             (R1.1, R1.5)
  * Ledoit-Wolf shrinkage value and sensitivity                                    (R2.8)
  * full log of the validation-only beta selection                                (R1.5)

Resumable: one JSON (+ one NPZ of cluster counts) per fold and seed.
Usage:
    python revision.py --cache <dir with train_cap.npz, test_cap.npz> --out results_rev
"""
import argparse, json, os, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

import safe_iomt as S

ALPHA_GRID = S.ALPHA_GRID                       # [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
ALPHA_STORE = [0.01, 0.05, 0.1]                 # alphas for which cluster counts are stored
BLOCK = 200                                     # records per within-capture block (group-aware bootstrap)
WCLIP = (0.01, 100.0)                           # clipping of density-ratio weights
RULES = ["class", "class+protocol", "protocol-quantile", "class+protocol-corr", "class-W", "class+protocol-W",
         "class+protocol-H", "class+protocol-H-W"]
METHODS = ["SAFE", "U", "A", "MSP", "Energy", "AE", "DeepSVDD", "IsoForest", "RF-MSP", "XGB-MSP"]
LW_GRID = [0.001, 0.01, 0.05, 0.1, 0.3, 0.6]


# ----------------------------------------------------------------------------- dedup
def row_keys(X, extra=None):
    """64-bit hash per row of X (optionally together with a label column)."""
    df = pd.DataFrame(X)
    if extra is not None:
        df["_lab"] = extra
    return pd.util.hash_pandas_object(df, index=False).to_numpy()


def dedup_data(D, keep):
    """Exact deduplication on the model features (+ family label), within the training pool,
    within the test sample, and removal of test rows identical to any training-pool row."""
    tr, te = D["train"], D["test"]
    st = {}
    ktr = row_keys(tr["X"][:, keep], tr["family"])
    ftr = row_keys(tr["X"][:, keep])
    first_tr = ~pd.Series(ktr).duplicated().to_numpy()
    st["train_pool_rows"] = int(len(ktr))
    st["train_pool_exact_duplicates"] = int((~first_tr).sum())
    # same feature vector, different family label (label conflicts)
    g = pd.DataFrame(dict(f=ftr, fam=tr["family"])).drop_duplicates()
    st["train_pool_feature_vectors_with_conflicting_labels"] = int(g.f.duplicated().sum())
    kte = row_keys(te["X"][:, keep], te["family"])
    fte = row_keys(te["X"][:, keep])
    first_te = ~pd.Series(kte).duplicated().to_numpy()
    st["test_rows"] = int(len(kte))
    st["test_exact_duplicates_within_test"] = int((~first_te).sum())
    in_train = np.isin(kte, ktr)
    st["test_rows_identical_to_train_pool_row_same_label"] = int(in_train.sum())
    st["test_rows_identical_to_train_pool_row_any_label"] = int(np.isin(fte, ftr).sum())
    keep_te = first_te & ~in_train
    st["test_rows_after_dedup"] = int(keep_te.sum())
    st["train_pool_rows_after_dedup"] = int(first_tr.sum())
    st["test_family_after_dedup"] = pd.Series(te["family"][keep_te]).value_counts().to_dict()
    st["train_family_after_dedup"] = pd.Series(tr["family"][first_tr]).value_counts().to_dict()
    st["test_duplicates_by_family"] = {f: int((~first_te & (te["family"] == f)).sum()) for f in S.FAMILIES}
    st["test_rows_by_family_before"] = pd.Series(te["family"]).value_counts().to_dict()
    # near-duplicates: identical after rounding each standardised feature to 0.01 SD (global preprocessing)
    prep = S.Prep().fit(tr["X"][first_tr][:, keep])
    Ztr = np.round(prep.transform(tr["X"][first_tr][:, keep]), 2)
    Zte = np.round(prep.transform(te["X"][keep_te][:, keep]), 2)
    ntr, nte = row_keys(Ztr), row_keys(Zte)
    st["near_dup_within_train_pool_after_exact_dedup"] = int(pd.Series(ntr).duplicated().sum())
    st["near_dup_within_test_after_exact_dedup"] = int(pd.Series(nte).duplicated().sum())
    st["near_dup_test_rows_matching_train_pool"] = int(np.isin(nte, ntr).sum())
    D2 = {"train": {k: (v[first_tr] if isinstance(v, np.ndarray) and len(v) == len(ktr) else v) for k, v in tr.items()},
          "test": {k: (v[keep_te] if isinstance(v, np.ndarray) and len(v) == len(kte) else v) for k, v in te.items()}}
    # cluster ids for the group-aware bootstrap: capture file x block of BLOCK consecutive records
    cap = D2["test"]["capture"]; cl = np.empty(len(cap), dtype=np.int64); nxt = 0
    for c in np.unique(cap):
        m = np.where(cap == c)[0]
        cl[m] = nxt + np.arange(len(m)) // BLOCK
        nxt = cl[m].max() + 1
    D2["test"]["cluster"] = cl
    st["n_clusters"] = int(nxt); st["n_test_captures"] = int(len(np.unique(cap)))
    return D2, st


# ----------------------------------------------------------------------------- p-values and rules
def mondrian_w(s_cal, g_cal, w_cal, s_test, g_test, w_test):
    """Weighted (shift-aware) Mondrian conformal p-values; small groups use the pooled calibration set."""
    p = np.empty(len(s_test)); fb = np.zeros(len(s_test), bool)
    def pv(sc, wc, s, wt):
        o = np.argsort(sc); sc, wc = sc[o], wc[o]
        tail = np.concatenate([np.cumsum(wc[::-1])[::-1], [0.0]])         # sum of weights with score >= sc[i]
        idx = np.searchsorted(sc, s, side="left")
        return (tail[idx] + wt) / (wc.sum() + wt)
    for g in np.unique(g_test):
        m = g_test == g; r = g_cal == g
        if r.sum() >= S.MIN_GROUP: p[m] = pv(s_cal[r], w_cal[r], s_test[m], w_test[m])
        else: p[m] = pv(s_cal, w_cal, s_test[m], w_test[m]); fb[m] = True
    return p, fb


def mondrian_h(s_cal, c_cal, pi_cal, s_test, c_test, pi_test, w_cal=None, w_test=None):
    """Hierarchical Mondrian p-values: class x protocol stratum; if it has < MIN_GROUP calibration records, the
    protocol stratum; if that is also too small, the pooled calibration set. Optional density-ratio weights.
    Returns p-values and the level used per test record (2 = class x protocol, 1 = protocol, 0 = pooled)."""
    if w_cal is None: w_cal, w_test = np.ones(len(s_cal)), np.ones(len(s_test))
    p = np.empty(len(s_test)); lvl = np.empty(len(s_test), int)
    def pv(sc, wc, s, wt):
        o = np.argsort(sc); sc, wc = sc[o], wc[o]
        tail = np.concatenate([np.cumsum(wc[::-1])[::-1], [0.0]])
        return (tail[np.searchsorted(sc, s, side="left")] + wt) / (wc.sum() + wt)
    gc = np.char.add(np.char.add(c_cal.astype(str), "|"), pi_cal); gt = np.char.add(np.char.add(c_test.astype(str), "|"), pi_test)
    for g in np.unique(gt):
        m = gt == g; r = gc == g
        if r.sum() >= S.MIN_GROUP: L = 2
        else:
            r = pi_cal == pi_test[m][0]; L = 1
            if r.sum() < S.MIN_GROUP: r = np.ones(len(s_cal), bool); L = 0
        p[m] = pv(s_cal[r], w_cal[r], s_test[m], w_test[m]); lvl[m] = L
    return p, lvl


def fallback_mask(g_cal, g_test):
    cnt = pd.Series(g_cal).value_counts()
    return np.array([cnt.get(g, 0) < S.MIN_GROUP for g in g_test])


def proto_quantile_flags(s_cal, pi_cal, s_test, pi_test, a):
    """Per-protocol empirical (1-a) quantile threshold of known calibration scores (no class, no conformal correction)."""
    f = np.zeros(len(s_test), bool)
    for g in np.unique(pi_test):
        r = pi_cal == g; ref = s_cal[r] if r.sum() >= S.MIN_GROUP else s_cal
        thr = np.quantile(ref, 1 - a, method="higher")
        m = pi_test == g; f[m] = s_test[m] > thr
    return f


def loo_class_pvals(s_cal, c_cal):
    """Leave-one-out class-conditional conformal p-values of the calibration records."""
    p = np.empty(len(s_cal))
    for c in np.unique(c_cal):
        m = np.where(c_cal == c)[0]; sc = np.sort(s_cal[m]); n = len(sc)
        ref = sc if n >= S.MIN_GROUP else np.sort(s_cal)
        ge = len(ref) - np.searchsorted(ref, s_cal[m], side="left")      # includes the record itself
        p[m] = ge / len(ref)
    return p


def corrected_alpha(p_cal, pi_cal, a):
    """Per-protocol level a' <= a such that the calibration false-unknown rate in each protocol is <= a."""
    out = {}
    for g in np.unique(pi_cal):
        pp = np.sort(p_cal[pi_cal == g])
        if len(pp) < S.MIN_GROUP: out[g] = a; continue
        k = int(np.floor(a * len(pp)))                                     # at most k flagged calibration records
        out[g] = min(a, pp[k] - 1e-12) if k < len(pp) else a
    return out


def domain_weights(Xcal, Xte, seed):
    """Density-ratio weights w(x) = p_test(x) / p_cal(x) from a probabilistic domain classifier (2-fold cross-fit
    over the unlabeled deployment records), clipped to WCLIP. Returns cal weights, test weights, domain AUROC."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed); half = rng.random(len(Xte)) < 0.5
    wte = np.empty(len(Xte)); wcal = np.zeros(len(Xcal)); aucs = []
    for h in [True, False]:
        A, B = Xte[half == h], Xte[half != h]
        Xd = np.vstack([Xcal, A]); yd = np.r_[np.zeros(len(Xcal)), np.ones(len(A))]
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed).fit(Xd, yd)
        ratio = len(Xcal) / len(A)
        pb = clf.predict_proba(B)[:, 1]; wte[half != h] = pb / np.maximum(1 - pb, 1e-12) * ratio
        pc = clf.predict_proba(Xcal)[:, 1]; wcal += 0.5 * pc / np.maximum(1 - pc, 1e-12) * ratio
        aucs.append(roc_auc_score(np.r_[np.zeros(len(Xcal)), np.ones(len(B))], np.r_[pc, pb]))
    return np.clip(wcal, *WCLIP), np.clip(wte, *WCLIP), float(np.mean(aucs))


# ----------------------------------------------------------------------------- metrics
def decomposition(pred_names, flag, ytrue, pi, classes):
    from sklearn.metrics import f1_score
    out = np.where(flag, "UNKNOWN", pred_names)
    unk = ytrue == "UNKNOWN"; ben = ytrue == "Benign"; katt = ~unk & ~ben; known = ~unk
    r = dict(benign_to_unknown=float(flag[ben].mean()),
             benign_to_known_attack=float((~flag & (pred_names != "Benign"))[ben].mean()),
             known_attack_to_unknown=float(flag[katt].mean()) if katt.any() else float("nan"),
             unknown_recall=float(flag[unk].mean()),
             unknown_alerted=float((out[unk] != "Benign").mean()),
             benign_false_alarm=float((out[ben] != "Benign").mean()),
             known_attack_acc=float((out[katt] == ytrue[katt]).mean()) if katt.any() else float("nan"),
             known_false_unknown=float(flag[known].mean()),
             openset_macro_f1=float(f1_score(ytrue, out, average="macro")))
    byp = {}
    for g in np.unique(pi):
        m = pi == g
        d = dict(n_known=int((m & known).sum()), n_benign=int((m & ben).sum()), n_unknown=int((m & unk).sum()))
        if d["n_known"]: d["known_false_unknown"] = float(flag[m & known].mean())
        if d["n_benign"]: d["benign_to_unknown"] = float(flag[m & ben].mean()); d["benign_to_known_attack"] = float((~flag & (pred_names != "Benign"))[m & ben].mean())
        if (m & katt).any(): d["known_attack_to_unknown"] = float(flag[m & katt].mean())
        if d["n_unknown"]: d["unknown_recall"] = float(flag[m & unk].mean())
        byp[g] = d
    r["by_protocol"] = byp
    vals = [v["known_false_unknown"] for v in byp.values() if v["n_known"] >= 100]
    r["worst_protocol_known_false_unknown"] = float(max(vals)) if vals else float("nan")
    r["by_true_class"] = {c: float(flag[ytrue == c].mean()) for c in classes if (ytrue == c).any()}
    return r


COUNT_COLS = ["ben_n", "ben_unk", "ben_katt", "katt_n", "katt_unk", "unk_n", "unk_flag", "known_n", "known_unk"]
PROTOS = S.PROTO_COLS + ["Other"]
COUNT_COLS += [f"{g}_{c}" for g in PROTOS for c in ["known_n", "known_unk"]]
FULL_COLS = COUNT_COLS + [f"{g}_{c}" for g in PROTOS for c in COUNT_COLS[:7]] + \
            [f"cls_{f}_{c}" for f in S.FAMILIES + ["UNKNOWN"] for c in ["n", "flag"]]
def cluster_counts(cluster, ncl, flag, pred_names, ytrue, pi, full=False):
    unk = ytrue == "UNKNOWN"; ben = ytrue == "Benign"; katt = ~unk & ~ben; known = ~unk
    base = [ben, ben & flag, ben & ~flag & (pred_names != "Benign"), katt, katt & flag, unk, unk & flag]
    cols = base + [known, known & flag]
    for g in PROTOS:
        cols += [known & (pi == g), known & (pi == g) & flag]
    if full:
        for g in PROTOS:
            cols += [b & (pi == g) for b in base]
        for f in S.FAMILIES + ["UNKNOWN"]:
            cols += [ytrue == f, (ytrue == f) & flag]
    return np.stack([np.bincount(cluster, weights=c.astype(float), minlength=ncl) for c in cols], 1).astype(np.int32)


def strata_table(g_cal, g_test, flag, known, a):
    """Per-stratum empirical false-unknown on known test traffic, with a one-sided exact binomial test of rate > a."""
    from scipy.stats import binomtest
    cnt = pd.Series(g_cal).value_counts(); rows = []
    for g in np.unique(g_test[known]):
        m = known & (g_test == g); n = int(m.sum()); k = int(flag[m].sum())
        rows.append(dict(stratum=str(g), n_cal=int(cnt.get(g, 0)), fallback=bool(cnt.get(g, 0) < S.MIN_GROUP),
                         n_test_known=n, false_unknown=k / n,
                         p_exceed=float(binomtest(k, n, a, alternative="greater").pvalue)))
    return rows


# ----------------------------------------------------------------------------- one fold x seed
class ClassMahaLW(S.ClassMaha):
    def fit(self, Z, y, classes, cap=50000, seed=0):
        from sklearn.covariance import LedoitWolf
        rng = np.random.default_rng(seed); mus, R = [], []
        for c in classes:
            Zc = Z[y == c]
            if len(Zc) > cap: Zc = Zc[rng.choice(len(Zc), cap, replace=False)]
            mu = Zc.mean(0); mus.append(mu); R.append(Zc - mu)
        self.mu = np.stack(mus); self.R = np.vstack(R)
        lw = LedoitWolf().fit(self.R); self.P = lw.precision_; self.shrinkage = float(lw.shrinkage_)
        return self
    def with_shrinkage(self, d):
        from sklearn.covariance import ShrunkCovariance
        m = S.ClassMaha(); m.mu = self.mu; m.P = ShrunkCovariance(shrinkage=d).fit(self.R).precision_
        return m


def job(fold, seed, D, cfg, out, keep_scores):
    from sklearn.ensemble import RandomForestClassifier, IsolationForest
    from sklearn.metrics import roc_auc_score
    import xgboost as xgb
    tr, te = D["train"], D["test"]; cols = list(tr["cols"])
    keep = [i for i, c in enumerate(cols) if c not in S.LEAK_FEATURES]
    unk_f = S.FOLDS[fold]; known_fams = [f for f in S.FAMILIES if f not in unk_f]
    pool = ~np.isin(tr["family"], unk_f)
    idx = np.where(pool)[0]; rng = np.random.default_rng(1000 + seed)
    part = np.empty(len(idx), dtype="<U5")
    for s in np.unique(tr["subclass"][idx]):
        m = np.where(tr["subclass"][idx] == s)[0]; m = rng.permutation(m); n = len(m)
        part[m[:int(.70 * n)]] = "train"; part[m[int(.70 * n):int(.85 * n)]] = "val"; part[m[int(.85 * n):]] = "cal"
    I = {p: idx[part == p] for p in ["train", "val", "cal"]}
    prep = S.Prep().fit(tr["X"][I["train"]][:, keep])
    X = {p: prep.transform(tr["X"][I[p]][:, keep]) for p in I}
    classes = known_fams; k = len(classes); cmap = {c: i for i, c in enumerate(classes)}
    y = {p: np.array([cmap[f] for f in tr["family"][I[p]]]) for p in I}
    g = {p: S.proto_group(tr["X"][I[p]], cols) for p in I}
    Xte = prep.transform(te["X"][:, keep]); gte = S.proto_group(te["X"], cols)
    ytrue = np.where(np.isin(te["family"], unk_f), "UNKNOWN", te["family"])
    is_unk = ytrue == "UNKNOWN"; is_ben = ytrue == "Benign"; known = ~is_unk
    cluster = te["cluster"]; ncl = int(cluster.max()) + 1

    bf = out / "open" / f"beta_{fold}.json"
    if bf.exists(): beta = json.load(open(bf))["beta"]
    else:
        beta, proxy = select_beta_logged(X, y, classes, cfg)
        S.save_json(dict(beta=beta, proxy_auroc_by_beta=proxy), bf)

    net, valf1, ep = S.train_mlp(X["train"], y["train"], X["val"], y["val"], k, seed, cfg)
    L = {p: S.mlp_forward(net, X[p]) for p in X}; Lte, Zte = S.mlp_forward(net, Xte)
    P = {p: S.softmax(L[p][0]) for p in L}; Pte = S.softmax(Lte)
    pred = {p: P[p].argmax(1) for p in P}; pred_te = Pte.argmax(1)
    maha = ClassMahaLW().fit(L["train"][1], y["train"], range(k), seed=seed)
    def scores(Pm, Lm, Zm):
        return dict(U=S.entropy_norm(Pm), A=maha.score(Zm), MSP=1 - Pm.max(1),
                    Energy=-np.log(np.exp(Lm - Lm.max(1, keepdims=True)).sum(1)) - Lm.max(1))
    Sc = {p: scores(P[p], L[p][0], L[p][1]) for p in ["val", "cal"]}; Ste = scores(Pte, Lte, Zte)
    nU, nA = S.Robust().fit(Sc["val"]["U"]), S.Robust().fit(Sc["val"]["A"])
    for d_ in (Sc["cal"], Ste):
        d_["SAFE"] = beta * nU(d_["U"]) + (1 - beta) * nA(d_["A"])
        d_["U"] = nU(d_["U"]); d_["A"] = nA(d_["A"])
    ae = S.train_ae(X["train"], X["val"], seed, cfg)
    Sc["cal"]["AE"] = S.ae_score(ae, X["cal"]); Ste["AE"] = S.ae_score(ae, Xte)
    sv = S.train_svdd(X["train"], X["val"], seed, cfg)
    Sc["cal"]["DeepSVDD"] = S.svdd_score(sv, X["cal"]); Ste["DeepSVDD"] = S.svdd_score(sv, Xte)
    rs = np.random.default_rng(seed); sub = rs.choice(len(X["train"]), min(100000, len(X["train"])), replace=False)
    iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(X["train"][sub])
    Sc["cal"]["IsoForest"] = -iso.score_samples(X["cal"]); Ste["IsoForest"] = -iso.score_samples(Xte)
    trees = {}
    rf = RandomForestClassifier(100, n_jobs=-1, random_state=seed).fit(X["train"], y["train"])
    xg = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist",
                           n_jobs=-1, random_state=seed).fit(X["train"], y["train"])
    for nm, m in [("RF-MSP", rf), ("XGB-MSP", xg)]:
        pc, pt = m.predict_proba(X["cal"]), m.predict_proba(Xte)
        trees[nm] = (pc.argmax(1), pt.argmax(1)); Sc["cal"][nm] = 1 - pc.max(1); Ste[nm] = 1 - pt.max(1)

    wcal, wte, dom_auc = domain_weights(X["cal"], Xte, seed)
    res = dict(fold=fold, seed=seed, unknown=unk_f, known=classes, beta=beta, mlp_val_macro_f1=valf1, mlp_epochs=ep,
               n_test=int(len(ytrue)), n_unknown=int(is_unk.sum()), n_benign=int(is_ben.sum()),
               n_cal=int(len(I["cal"])), n_train=int(len(I["train"])), n_val=int(len(I["val"])),
               lw_shrinkage=maha.shrinkage, domain_auroc=dom_auc,
               weight_quantiles=dict(cal=np.quantile(wcal, [.01, .5, .99]).tolist(), test=np.quantile(wte, [.01, .5, .99]).tolist()),
               protocol_counts=dict(cal=pd.Series(g["cal"]).value_counts().to_dict(), test=pd.Series(gte).value_counts().to_dict(),
                                    test_known=pd.Series(gte[known]).value_counts().to_dict()),
               methods={})
    counts = {}
    for mth in METHODS:
        pc, pt = trees[mth] if mth in trees else (pred["cal"], pred_te)
        sc, st = Sc["cal"][mth], Ste[mth]
        pnames = np.array(classes)[pt]
        r = dict(S.unknown_metrics(st, is_unk, is_ben))
        G = dict(cls=(pc.astype(str), pt.astype(str)),
                 cp=(np.char.add(np.char.add(pc.astype(str), "|"), g["cal"]), np.char.add(np.char.add(pt.astype(str), "|"), gte)))
        r["fallback"] = {}
        for nm, (gc, gt) in G.items():
            fbm = fallback_mask(gc, gt)
            r["fallback"][nm] = dict(n_strata_cal=int(len(np.unique(gc))), n_strata_test=int(len(np.unique(gt))),
                                     n_strata_test_fallback=int(len(np.unique(gt[fbm]))),
                                     test_records_fallback=int(fbm.sum()), test_known_fallback=int((fbm & known).sum()),
                                     test_records_fallback_frac=float(fbm.mean()),
                                     cal_records_in_small_strata=int(sum(v for v in pd.Series(gc).value_counts() if v < S.MIN_GROUP)))
        pv = {}
        pv["class"] = S.mondrian_pvals(sc, G["cls"][0], st, G["cls"][1])
        pv["class+protocol"] = S.mondrian_pvals(sc, G["cp"][0], st, G["cp"][1])
        pv["class-W"] = mondrian_w(sc, G["cls"][0], wcal, st, G["cls"][1], wte)[0]
        pv["class+protocol-W"] = mondrian_w(sc, G["cp"][0], wcal, st, G["cp"][1], wte)[0]
        pv["class+protocol-H"], lvl = mondrian_h(sc, pc, g["cal"], st, pt, gte)
        pv["class+protocol-H-W"] = mondrian_h(sc, pc, g["cal"], st, pt, gte, wcal, wte)[0]
        r["fallback"]["cp-H"] = dict(test_records_protocol_level=int((lvl == 1).sum()), test_records_pooled=int((lvl == 0).sum()),
                                     test_known_protocol_level=int(((lvl == 1) & known).sum()), test_known_pooled=int(((lvl == 0) & known).sum()))
        ploo = loo_class_pvals(sc, G["cls"][0])
        for rule in RULES:
            r[rule] = {}
            for a in ALPHA_GRID:
                if rule == "protocol-quantile": flag = proto_quantile_flags(sc, g["cal"], st, gte, a)
                elif rule == "class+protocol-corr":
                    ac = corrected_alpha(ploo, g["cal"], a); flag = pv["class"] <= np.array([ac.get(x, a) for x in gte])
                else: flag = pv[rule] <= a
                r[rule][str(a)] = decomposition(pnames, flag, ytrue, gte, classes)
                if a in ALPHA_STORE:
                    counts[f"{mth}|{rule}|{a}"] = cluster_counts(cluster, ncl, flag, pnames, ytrue, gte, full=(a == 0.05 and rule in ("class", "class+protocol", "class+protocol-H")))
                if a == 0.05 and rule in ("class", "class+protocol", "class+protocol-W", "class+protocol-H", "class+protocol-H-W"):
                    gg = G["cls"] if rule == "class" else G["cp"]
                    r[rule]["strata@0.05"] = strata_table(gg[0], gg[1], flag, known, a)
                    capk = te["capture"][known]
                    r[rule]["captures@0.05"] = {c: dict(n=int((capk == c).sum()), false_unknown=float(flag[known][capk == c].mean()))
                                               for c in np.unique(capk)}
        res["methods"][mth] = r
    # benign-only reference rule of the original design (ablation)
    bidx = classes.index("Benign"); bm = S.ClassMaha().fit(L["train"][1], y["train"], [bidx], seed=seed)
    sAB_c, sAB_t = bm.score(L["cal"][1])[y["cal"] == bidx], bm.score(Zte)
    pAB = S.mondrian_pvals(sAB_c, np.zeros(len(sAB_c), int), sAB_t, np.zeros(len(sAB_t), int))
    res["benign_reference"] = {str(a): decomposition(np.array(classes)[pred_te], pAB <= a, ytrue, gte, classes) for a in [0.01, 0.05]}
    # Ledoit-Wolf sensitivity for the class distance
    lw = {}
    for d in LW_GRID + ["LW"]:
        mh = maha if d == "LW" else maha.with_shrinkage(d)
        a_c, a_t = mh.score(L["cal"][1]), mh.score(Zte)
        e = dict(auroc=float(roc_auc_score(is_unk, a_t)))
        for rule, (gc, gt) in [("class", (pred["cal"].astype(str), pred_te.astype(str))),
                               ("class+protocol", (np.char.add(np.char.add(pred["cal"].astype(str), "|"), g["cal"]),
                                                   np.char.add(np.char.add(pred_te.astype(str), "|"), gte)))]:
            p_ = S.mondrian_pvals(a_c, gc, a_t, gt)
            if rule == "class+protocol": e["class+protocol-H"] = None
            dd = decomposition(np.array(classes)[pred_te], p_ <= 0.05, ytrue, gte, classes)
            e[rule] = {k_: dd[k_] for k_ in ["known_false_unknown", "worst_protocol_known_false_unknown", "unknown_recall", "benign_false_alarm"]}
        p_ = mondrian_h(a_c, pred["cal"], g["cal"], a_t, pred_te, gte)[0]
        dd = decomposition(np.array(classes)[pred_te], p_ <= 0.05, ytrue, gte, classes)
        e["class+protocol-H"] = {k_: dd[k_] for k_ in ["known_false_unknown", "worst_protocol_known_false_unknown", "unknown_recall", "benign_false_alarm"]}
        lw[str(d)] = e
    res["lw_sensitivity"] = lw
    # exchangeable reference (half of the known test records calibrate the other half)
    kt = np.where(known)[0]; rr = np.random.default_rng(seed).permutation(kt); A_, B_ = rr[:len(rr) // 2], rr[len(rr) // 2:]
    res["exchangeable_reference"] = {}
    for mth in ["A", "SAFE"]:
        for rule in ["class", "class+protocol"]:
            ga = pred_te.astype(str) if rule == "class" else np.char.add(np.char.add(pred_te.astype(str), "|"), gte)
            p_ = S.mondrian_pvals(Ste[mth][A_], ga[A_], Ste[mth][B_], ga[B_])
            res["exchangeable_reference"][f"{mth}|{rule}"] = {str(a): dict(overall=float((p_ <= a).mean()),
                                                                         worst=S.worst_group(p_ <= a, np.ones(len(B_), bool), gte[B_]))
                                                            for a in ALPHA_GRID}
        p_ = mondrian_h(Ste[mth][A_], pred_te[A_], gte[A_], Ste[mth][B_], pred_te[B_], gte[B_])[0]
        res["exchangeable_reference"][f"{mth}|class+protocol-H"] = {str(a): dict(overall=float((p_ <= a).mean()),
                                                                               worst=S.worst_group(p_ <= a, np.ones(len(B_), bool), gte[B_]))
                                                                  for a in ALPHA_GRID}
    np.savez_compressed(out / "open" / f"counts_{fold}_s{seed}.npz", **{k_.replace("|", "__"): v for k_, v in counts.items()})
    if keep_scores:
        np.savez_compressed(out / "open" / f"scores_{fold}_s{seed}.npz", is_unk=is_unk, is_ben=is_ben, group=gte,
                            **{m: Ste[m].astype(np.float32) for m in METHODS})
    return res


def select_beta_logged(X, y, classes, cfg):
    """Same nested proxy-unknown holdout as safe_iomt.select_beta, but returns the full proxy-AUROC table."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0); aucs = {b: [] for b in S.BETA_GRID}; per = {}
    bidx = classes.index("Benign")
    for f in range(len(classes)):
        if f == bidx: continue
        rest = [c for c in range(len(classes)) if c != f]
        def capsub(Xp, yp):
            kk = []
            for c in np.unique(yp):
                m = np.where(yp == c)[0]
                kk.append(m if len(m) <= cfg["beta_cap"] else rng.choice(m, cfg["beta_cap"], replace=False))
            return np.concatenate(kk)
        mtr = capsub(X["train"], y["train"]); mtr = mtr[y["train"][mtr] != f]
        mva = capsub(X["val"], y["val"]); remap = {c: i for i, c in enumerate(rest)}
        ytr2 = np.array([remap[c] for c in y["train"][mtr]]); vin = y["val"][mva] != f
        yva2 = np.array([remap[c] for c in y["val"][mva][vin]])
        net, _, _ = S.train_mlp(X["train"][mtr], ytr2, X["val"][mva][vin], yva2, len(rest), 0, cfg)
        Ltr, Ztr = S.mlp_forward(net, X["train"][mtr]); Lva, Zva = S.mlp_forward(net, X["val"][mva])
        mh = S.ClassMaha().fit(Ztr, ytr2, range(len(rest)))
        U = S.entropy_norm(S.softmax(Lva)); A = mh.score(Zva)
        nU, nA = S.Robust().fit(U[vin]), S.Robust().fit(A[vin]); lab = (~vin).astype(int)
        per[classes[f]] = {}
        for b in S.BETA_GRID:
            v = roc_auc_score(lab, b * nU(U) + (1 - b) * nA(A)); aucs[b].append(v); per[classes[f]][str(b)] = float(v)
    mean = {str(b): float(np.mean(v)) for b, v in aucs.items()}
    best = float(max(mean, key=mean.get)); S.log(f"  beta selection (proxy AUROC): {mean} -> beta={best}")
    return best, dict(mean=mean, per_proxy_family=per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--out", default="results_rev")
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--folds", default=None)
    a = ap.parse_args(); cfg = S.QUICK if a.quick else S.CFG
    out = Path(a.out); (out / "open").mkdir(parents=True, exist_ok=True); S.LOG = str(out / "run_log.txt")
    S.log("=" * 60); S.log("revision run", vars(a), cfg, "backend", S.BACKEND)
    D = {"train": dict(np.load(Path(a.cache) / "train_cap.npz")), "test": dict(np.load(Path(a.cache) / "test_cap.npz"))}
    if a.quick:
        r = np.random.default_rng(0)
        for s_ in ["train", "test"]:
            n = len(D[s_]["X"]); m = np.sort(r.choice(n, n // 40, replace=False))
            D[s_] = {k_: (v[m] if isinstance(v, np.ndarray) and len(v) == n else v) for k_, v in D[s_].items()}
    cols = list(D["train"]["cols"]); keep = [i for i, c in enumerate(cols) if c not in S.LEAK_FEATURES]
    D, st = dedup_data(D, keep); S.save_json(st, out / "dedup_audit.json"); S.log("dedup:", st)
    folds = a.folds.split(",") if a.folds else list(S.FOLDS)
    for seed in cfg["seeds"]:
        for fold in folds:
            jf = out / "open" / f"{fold}_s{seed}.json"
            if jf.exists(): continue
            t0 = time.time(); S.log(f"fold={fold} seed={seed}")
            r = job(fold, seed, D, cfg, out, keep_scores=(seed == cfg["seeds"][0]))
            r["seconds"] = time.time() - t0; S.save_json(r, jf)
            m = r["methods"]["A"]["class+protocol"]["0.05"]
            S.log(f"  A: AUROC={r['methods']['A']['auroc']:.3f} worst={m['worst_protocol_known_false_unknown']:.3f} "
                  f"recall={m['unknown_recall']:.3f} domainAUC={r['domain_auroc']:.3f} ({r['seconds']:.0f}s)")
    S.log("ALL DONE")


if __name__ == "__main__":
    main()
