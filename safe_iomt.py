"""
SAFE-IoMT experiment pipeline (CICIoMT2024, Wi-Fi/MQTT CSVs).

Resumable: every unit of work writes its own result file and is skipped on re-run,
so a power cut only loses the job that was running.

Usage:
    python safe_iomt.py --data <CICIoMT2024 WiFI_and_MQTT folder> --out results
    python safe_iomt.py --data <folder> --out results --quick     # 10-15 minute smoke test

Stages run in order: audit -> closed -> open -> efficiency -> summary (figures + tables).
Run a single stage with --stage <name>.
"""
import argparse, glob, json, math, os, re, sys, time, pickle, traceback
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- config
FAMILIES = ["Benign", "DDoS", "DoS", "Recon", "Spoofing", "MQTT"]
# open-set folds: name -> held-out (unknown) families
FOLDS = {
    "DDoS": ["DDoS"],
    "DoS": ["DoS"],
    "Recon": ["Recon"],
    "Spoofing": ["Spoofing"],
    "MQTT": ["MQTT"],
    "TCPIP-Flood": ["DDoS", "DoS"],     # mechanism-disjoint holdout: all TCP/IP floods
}
ALPHAS_MAIN = [0.01, 0.05]
ALPHA_GRID = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
BETA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
LEAK_FEATURES = ["IAT"]                  # dropped for open-set (see audit: capture-time artefact)
PROTO_COLS = ["TCP", "UDP", "ICMP", "ARP"]
MIN_GROUP = 50                           # Mondrian group size below which we fall back

CFG = dict(train_cap=25000, test_cap=20000, seeds=[0, 1, 2, 3, 4], closed_seeds=[0, 1, 2],
           epochs=30, patience=4, batch=512, beta_cap=8000)
QUICK = dict(train_cap=1500, test_cap=1000, seeds=[0], closed_seeds=[0],
             epochs=4, patience=2, batch=256, beta_cap=600)

LOG = None
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(s + "\n")

def save_json(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)

# ----------------------------------------------------------------------------- data
def parse_name(fn):
    b = os.path.basename(fn)
    cap = re.sub(r"_(train|test)\.pcap.*\.csv$", "", b)
    sub = re.sub(r"\d+$", "", cap)
    if sub.startswith("Benign"): fam, sub = "Benign", "Benign"
    elif sub.startswith("ARP"): fam, sub = "Spoofing", "ARP_Spoofing"
    elif sub.startswith("MQTT"): fam = "MQTT"
    elif sub.startswith("Recon"): fam = "Recon"
    elif "DDoS" in sub: fam = "DDoS"
    elif "DoS" in sub: fam = "DoS"
    else: raise ValueError(b)
    return fam, sub, cap

def list_files(data, split):
    fs = [f for f in sorted(glob.glob(os.path.join(data, split, "*.csv"))) if "(1)" not in f]
    if not fs:
        sys.exit(f"No CSV files found in {os.path.join(data, split)}")
    return fs

def load_split(data, split, cap, cache, rng_seed=0):
    """Load a split, sampling at most `cap` rows per subclass (None = all rows)."""
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return {k: z[k] for k in z.files}
    files = list_files(data, split)
    meta = [parse_name(f) for f in files]
    nfiles = pd.Series([m[1] for m in meta]).value_counts().to_dict()
    rng = np.random.default_rng(rng_seed)
    X, fam, sub, capn, full_rows = [], [], [], [], {}
    cols = None
    for f, (fa, su, ca) in zip(files, meta):
        df = pd.read_csv(f, dtype=np.float32, engine="c")
        if cols is None: cols = list(df.columns)
        df = df[cols]
        full_rows[ca] = len(df)
        if cap is not None:
            k = int(math.ceil(cap / nfiles[su]))
            if su == "Benign": k = len(df)                # keep all benign traffic
            if len(df) > k:
                df = df.iloc[np.sort(rng.choice(len(df), k, replace=False))]
        X.append(df.to_numpy(np.float32)); n = len(df)
        fam += [fa] * n; sub += [su] * n; capn += [ca] * n
        log(f"  {split}: {ca:32s} kept {n:>8d} of {full_rows[ca]:>8d}")
    out = dict(X=np.vstack(X), family=np.array(fam), subclass=np.array(sub),
               capture=np.array(capn), cols=np.array(cols),
               full_caps=np.array(list(full_rows.keys())), full_rows=np.array(list(full_rows.values())))
    np.savez(cache, **out)
    return out

class Prep:
    """inf->nan, median impute, signed log1p, standardise. Fitted on training rows only."""
    def fit(self, X):
        X = np.where(np.isfinite(X), X, np.nan)
        self.med = np.nanmedian(X, axis=0); self.med = np.where(np.isfinite(self.med), self.med, 0)
        Z = self._t(X)
        self.mu = Z.mean(0); self.sd = Z.std(0); self.sd[self.sd < 1e-6] = 1.0
        return self
    def _t(self, X):
        X = np.where(np.isfinite(X), X, np.nan)
        X = np.where(np.isnan(X), self.med, X)
        return np.sign(X) * np.log1p(np.abs(X))
    def transform(self, X):
        return ((self._t(X) - self.mu) / self.sd).astype(np.float32)

def proto_group(Xraw, cols):
    cols = list(cols); P = np.stack([Xraw[:, cols.index(c)] for c in PROTO_COLS], 1)
    P = np.nan_to_num(P)
    g = np.array(PROTO_COLS)[P.argmax(1)]
    g = np.where(P.max(1) >= 0.5, g, "Other")
    return g

# ----------------------------------------------------------------------------- models
try:
    import torch as _torch_probe  # noqa: F401
    BACKEND = "torch"
except Exception:
    BACKEND = "sklearn-fallback"   # code-testing only; the paper's runs must show backend=torch

class _SkNet:
    """Fallback MLP (same 128-64 ReLU architecture) used only when PyTorch is unavailable."""
    def __init__(self, m): self.m = m
    def parameters(self):
        class P:
            def __init__(s, a): s.a = a
            def numel(s): return s.a.size
        return [P(a) for a in self.m.coefs_ + self.m.intercepts_]
    def state_dict(self): return {"coefs": self.m.coefs_, "intercepts": self.m.intercepts_}

def _sk_hidden(m, X):
    h = X
    for W, b in zip(m.coefs_[:-1], m.intercepts_[:-1]): h = np.maximum(h @ W + b, 0)
    return h

def torch_setup():
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return torch

def make_mlp(d, k):
    torch = torch_setup(); nn = torch.nn
    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.enc = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2))
            s.head = nn.Linear(64, k)
        def forward(s, x):
            z = s.enc(x); return s.head(z), z
    return Net()

def train_mlp(Xtr, ytr, Xva, yva, k, seed, cfg):
    from sklearn.metrics import f1_score
    if BACKEND != "torch":
        from sklearn.neural_network import MLPClassifier
        m = MLPClassifier((128, 64), alpha=1e-4, batch_size=cfg["batch"], max_iter=cfg["epochs"],
                          early_stopping=True, n_iter_no_change=cfg["patience"], random_state=seed).fit(Xtr, ytr)
        net = _SkNet(m); f = f1_score(yva, mlp_forward(net, Xva)[0].argmax(1), average="macro")
        if m.classes_.size != k: raise RuntimeError("missing class in training data")
        return net, f, m.n_iter_
    torch = torch_setup()
    torch.manual_seed(seed); np.random.seed(seed)
    net = make_mlp(Xtr.shape[1], k)
    cnt = np.bincount(ytr, minlength=k).astype(np.float64); w = cnt.sum() / (k * np.maximum(cnt, 1))
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr.astype(np.int64))
    best, best_state, bad = -1, None, 0
    rng = np.random.default_rng(seed)
    for ep in range(cfg["epochs"]):
        net.train(); perm = torch.from_numpy(rng.permutation(len(Xt)))
        for i in range(0, len(Xt), cfg["batch"]):
            b = perm[i:i + cfg["batch"]]
            opt.zero_grad(); out, _ = net(Xt[b]); l = lossf(out, yt[b]); l.backward(); opt.step()
        pv = mlp_forward(net, Xva)[0].argmax(1)
        f = f1_score(yva, pv, average="macro")
        if f > best + 1e-4:
            best, bad = f, 0; best_state = {kk: v.clone() for kk, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]: break
    net.load_state_dict(best_state); net.eval()
    return net, best, ep + 1

def mlp_forward(net, X, bs=8192):
    if isinstance(net, _SkNet):
        Z = _sk_hidden(net.m, X); return Z @ net.m.coefs_[-1] + net.m.intercepts_[-1], Z
    torch = torch_setup(); net.eval(); L, Z = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            l, z = net(torch.from_numpy(X[i:i + bs])); L.append(l.numpy()); Z.append(z.numpy())
    return np.vstack(L), np.vstack(Z)

def train_ae(Xtr, Xva, seed, cfg):
    if BACKEND != "torch":
        from sklearn.neural_network import MLPRegressor
        return _SkNet(MLPRegressor(hidden_layer_sizes=(32, 16, 32), max_iter=cfg["epochs"], batch_size=cfg["batch"],
                                   random_state=seed).fit(Xtr, Xtr))
    torch = torch_setup(); nn = torch.nn; torch.manual_seed(seed)
    d = Xtr.shape[1]
    net = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(),
                        nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, d))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3); Xt = torch.from_numpy(Xtr)
    rng = np.random.default_rng(seed); best, bs, bad = 1e18, None, 0
    for ep in range(cfg["epochs"]):
        net.train(); perm = torch.from_numpy(rng.permutation(len(Xt)))
        for i in range(0, len(Xt), cfg["batch"]):
            b = perm[i:i + cfg["batch"]]; opt.zero_grad()
            l = ((net(Xt[b]) - Xt[b]) ** 2).mean(); l.backward(); opt.step()
        v = ae_score(net, Xva).mean()
        if v < best - 1e-6: best, bad, bs = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]: break
    net.load_state_dict(bs); net.eval(); return net

def ae_score(net, X, bs=8192):
    if isinstance(net, _SkNet): return ((net.m.predict(X) - X) ** 2).mean(1)
    torch = torch_setup(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.from_numpy(X[i:i + bs]); out.append(((net(x) - x) ** 2).mean(1).numpy())
    return np.concatenate(out)

def train_svdd(Xtr, Xva, seed, cfg):
    if BACKEND != "torch":   # fallback: fixed random ReLU projection + centre (testing only)
        r = np.random.default_rng(seed); W1 = r.normal(size=(Xtr.shape[1], 64)) / 8; W2 = r.normal(size=(64, 32)) / 8
        f = lambda X: np.maximum(X @ W1, 0) @ W2
        return (f, f(Xtr[:20000]).mean(0))
    torch = torch_setup(); nn = torch.nn; torch.manual_seed(seed)
    d = Xtr.shape[1]
    net = nn.Sequential(nn.Linear(d, 64, bias=False), nn.ReLU(), nn.Linear(64, 32, bias=False))
    Xt = torch.from_numpy(Xtr)
    with torch.no_grad():
        c = net(Xt[:min(20000, len(Xt))]).mean(0)
        c[(c.abs() < 0.01)] = 0.01
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-6)
    rng = np.random.default_rng(seed); best, bs, bad = 1e18, None, 0
    for ep in range(cfg["epochs"]):
        perm = torch.from_numpy(rng.permutation(len(Xt)))
        for i in range(0, len(Xt), cfg["batch"]):
            b = perm[i:i + cfg["batch"]]; opt.zero_grad()
            l = ((net(Xt[b]) - c) ** 2).sum(1).mean(); l.backward(); opt.step()
        v = svdd_score((net, c), Xva).mean()
        if v < best - 1e-6: best, bad, bs = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]: break
    net.load_state_dict(bs); return (net, c)

def svdd_score(m, X, bs=8192):
    if BACKEND != "torch": f, c = m; return ((f(X) - c) ** 2).sum(1)
    torch = torch_setup(); net, c = m; out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(((net(torch.from_numpy(X[i:i + bs])) - c) ** 2).sum(1).numpy())
    return np.concatenate(out)

def softmax(L):
    L = L - L.max(1, keepdims=True); E = np.exp(L); return E / E.sum(1, keepdims=True)

def entropy_norm(P):
    k = P.shape[1]; return -(P * np.log(P + 1e-12)).sum(1) / math.log(k)

class ClassMaha:
    """Min class-conditional Mahalanobis distance with tied Ledoit-Wolf covariance."""
    def fit(self, Z, y, classes, cap=50000, seed=0):
        from sklearn.covariance import LedoitWolf
        rng = np.random.default_rng(seed); mus, R = [], []
        for c in classes:
            Zc = Z[y == c]
            if len(Zc) > cap: Zc = Zc[rng.choice(len(Zc), cap, replace=False)]
            mu = Zc.mean(0); mus.append(mu); R.append(Zc - mu)
        self.mu = np.stack(mus); self.P = LedoitWolf().fit(np.vstack(R)).precision_
        return self
    def score(self, Z):
        D = []
        for mu in self.mu:
            d = Z - mu; D.append(np.einsum("ij,jk,ik->i", d, self.P, d))
        return np.min(np.stack(D, 1), 1)

class Robust:
    def fit(self, s):
        self.m = np.median(s); q = np.percentile(s, [25, 75]); self.s = max(q[1] - q[0], 1e-9); return self
    def __call__(self, s): return (s - self.m) / self.s

# ----------------------------------------------------------------------------- conformal
def mondrian_pvals(s_cal, g_cal, s_test, g_test):
    """Upper-tail conformal p-values computed within groups; small groups use pooled scores."""
    p = np.empty(len(s_test))
    pooled = np.sort(s_cal)
    def pv(sorted_cal, s):
        n = len(sorted_cal); ge = n - np.searchsorted(sorted_cal, s, side="left")
        return (1 + ge) / (n + 1)
    for g in np.unique(g_test):
        m = g_test == g; ref = s_cal[g_cal == g]
        ref = np.sort(ref) if len(ref) >= MIN_GROUP else pooled
        p[m] = pv(ref, s_test[m])
    return p

# ----------------------------------------------------------------------------- metrics
def unknown_metrics(score, is_unk, is_benign):
    from sklearn.metrics import roc_auc_score, average_precision_score
    r = dict(auroc=roc_auc_score(is_unk, score), auprc=average_precision_score(is_unk, score))
    thr = np.percentile(score[is_benign], 95)
    r["tpr_at_5fpr_benign"] = float((score[is_unk] > thr).mean())
    known = ~is_unk
    thr2 = np.percentile(score[known], 95)
    r["tpr_at_5fpr_known"] = float((score[is_unk] > thr2).mean())
    return r

def decision_metrics(pred, flag, y_true_name, classes, groups_test):
    """pred: predicted known-class index; flag: unknown flag; y_true_name: true family or 'UNKNOWN'."""
    from sklearn.metrics import f1_score
    names = np.array(classes)[pred]; out = np.where(flag, "UNKNOWN", names)
    unk = y_true_name == "UNKNOWN"; ben = y_true_name == "Benign"; katt = ~unk & ~ben
    r = dict(
        unknown_recall=float(flag[unk].mean()),
        unknown_as_benign=float((out[unk] == "Benign").mean()),
        unknown_alerted=float((out[unk] != "Benign").mean()),   # flagged OR called a known attack
        benign_false_alarm=float((out[ben] != "Benign").mean()),
        benign_false_unknown=float(flag[ben].mean()),
        known_attack_false_unknown=float(flag[katt].mean()) if katt.any() else float("nan"),
        known_attack_acc=float((out[katt] == y_true_name[katt]).mean()) if katt.any() else float("nan"),
        openset_macro_f1=float(f1_score(y_true_name, out, average="macro")),
    )
    pg = {}
    for g in np.unique(groups_test[ben]):
        m = ben & (groups_test == g)
        if m.sum() >= 100: pg[g] = float((out[m] != "Benign").mean())
    r["benign_false_alarm_by_protocol"] = pg
    r["benign_false_alarm_worst_protocol"] = max(pg.values()) if pg else float("nan")
    return r

# ----------------------------------------------------------------------------- stages
def stage_audit(D, out):
    f = out / "audit.json"
    if f.exists(): log("audit: done already"); return
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import f1_score
    tr, te = D["train"], D["test_full"]; cols = list(tr["cols"])
    res = {}
    for nm, d in [("train", tr), ("test", te)]:
        X = d["X"]
        res[nm] = dict(
            rows_full=dict(zip(d["full_caps"].tolist(), d["full_rows"].tolist())),
            rows_full_total=int(d["full_rows"].sum()),
            rows_used=int(len(X)),
            family_used=pd.Series(d["family"]).value_counts().to_dict(),
            subclass_used=pd.Series(d["subclass"]).value_counts().to_dict(),
            n_features=len(cols), nan=int(np.isnan(X).sum()), inf=int(np.isinf(X).sum()),
            duplicate_rows=int(pd.DataFrame(X).duplicated().sum()),
        )
        log("audit", nm, res[nm]["rows_full_total"], "rows in files,", res[nm]["rows_used"], "used")
    htr = set(pd.util.hash_pandas_object(pd.DataFrame(tr["X"]), index=False).values)
    hte = pd.util.hash_pandas_object(pd.DataFrame(te["X"]), index=False).values
    res["test_rows_identical_to_train_row"] = int(np.isin(hte, list(htr)).sum())
    res["constant_features_train"] = [c for i, c in enumerate(cols) if np.nanstd(tr["X"][:, i]) == 0]
    # single-feature separability (capture artefact check)
    rng = np.random.default_rng(0)
    i1 = rng.choice(len(tr["X"]), min(200000, len(tr["X"])), replace=False)
    i2 = rng.choice(len(te["X"]), min(200000, len(te["X"])), replace=False)
    sf = {}
    for j, c in enumerate(cols):
        a = np.nan_to_num(tr["X"][i1, j:j + 1], posinf=0, neginf=0)
        b = np.nan_to_num(te["X"][i2, j:j + 1], posinf=0, neginf=0)
        m = DecisionTreeClassifier(max_depth=6, random_state=0).fit(a, tr["family"][i1])
        sf[c] = float(f1_score(te["family"][i2], m.predict(b), average="macro"))
    res["single_feature_macroF1_6class"] = dict(sorted(sf.items(), key=lambda x: -x[1]))
    j = cols.index("IAT")
    res["IAT_summary_by_family_train"] = {
        fa: dict(zip(["p5", "p50", "p95"], np.percentile(tr["X"][tr["family"] == fa, j], [5, 50, 95]).tolist()))
        for fa in FAMILIES}
    save_json(res, f); log("audit: written")

def label_tasks(fam, sub):
    return {"2class": np.where(fam == "Benign", "Benign", "Attack"), "6class": fam, "19class": sub}

def stage_closed(D, out, cfg):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    import xgboost as xgb
    jobs = out / "closed"; jobs.mkdir(exist_ok=True)
    tr, te = D["train"], D["test_full"]; cols = list(tr["cols"])
    for featset in ["all", "clean"]:
        keep = [i for i, c in enumerate(cols) if featset == "all" or c not in LEAK_FEATURES]
        prep = Prep().fit(tr["X"][:, keep]); Xtr = prep.transform(tr["X"][:, keep]); Xte = prep.transform(te["X"][:, keep])
        Ytr, Yte = label_tasks(tr["family"], tr["subclass"]), label_tasks(te["family"], te["subclass"])
        for task in ["2class", "6class", "19class"]:
            if featset == "clean" and task != "6class": continue
            classes = np.unique(Ytr[task]); ytr = np.searchsorted(classes, Ytr[task]); yte = np.searchsorted(classes, Yte[task])
            for model in ["LR", "RF", "XGB", "MLP"]:
                for seed in (cfg["closed_seeds"] if model != "LR" else [0]):
                    jf = jobs / f"{featset}_{task}_{model}_s{seed}.json"
                    if jf.exists(): continue
                    t0 = time.time()
                    if model == "LR":
                        m = LogisticRegression(max_iter=300, n_jobs=-1).fit(Xtr, ytr); pr = m.predict(Xte)
                    elif model == "RF":
                        m = RandomForestClassifier(100, n_jobs=-1, random_state=seed).fit(Xtr, ytr); pr = m.predict(Xte)
                    elif model == "XGB":
                        m = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist",
                                              n_jobs=-1, random_state=seed).fit(Xtr, ytr); pr = m.predict(Xte)
                    else:
                        rng = np.random.default_rng(seed); va = rng.random(len(Xtr)) < 0.1
                        net, _, _ = train_mlp(Xtr[~va], ytr[~va], Xtr[va], ytr[va], len(classes), seed, cfg)
                        pr = mlp_forward(net, Xte)[0].argmax(1)
                    p, r, f, _ = precision_recall_fscore_support(yte, pr, average="macro", zero_division=0)
                    res = dict(backend=BACKEND, featset=featset, task=task, model=model, seed=seed, n_test=int(len(yte)),
                               accuracy=accuracy_score(yte, pr), macro_precision=p, macro_recall=r, macro_f1=f,
                               seconds=time.time() - t0)
                    save_json(res, jf)
                    log(f"closed {featset} {task} {model} s{seed}: acc={res['accuracy']:.4f} F1={f:.4f}")

def openset_job(fold, seed, D, cfg, out, keep_scores):
    from sklearn.ensemble import RandomForestClassifier, IsolationForest
    from sklearn.metrics import roc_auc_score
    import xgboost as xgb
    tr, te = D["train"], D["test"]; cols = list(tr["cols"])
    keep = [i for i, c in enumerate(cols) if c not in LEAK_FEATURES]
    unk_f = FOLDS[fold]
    known_fams = [f for f in FAMILIES if f not in unk_f]
    # ---- partition training pool (known families only) into train / val / calib, stratified by subclass
    pool = ~np.isin(tr["family"], unk_f)
    idx = np.where(pool)[0]; rng = np.random.default_rng(1000 + seed)
    part = np.empty(len(idx), dtype="<U5")
    for s in np.unique(tr["subclass"][idx]):
        m = np.where(tr["subclass"][idx] == s)[0]; m = rng.permutation(m); n = len(m)
        part[m[:int(.70 * n)]] = "train"; part[m[int(.70 * n):int(.85 * n)]] = "val"; part[m[int(.85 * n):]] = "cal"
    I = {p: idx[part == p] for p in ["train", "val", "cal"]}
    prep = Prep().fit(tr["X"][I["train"]][:, keep])
    X = {p: prep.transform(tr["X"][I[p]][:, keep]) for p in I}
    classes = known_fams; k = len(classes)
    cmap = {c: i for i, c in enumerate(classes)}
    y = {p: np.array([cmap[f] for f in tr["family"][I[p]]]) for p in I}
    g = {p: proto_group(tr["X"][I[p]], cols) for p in I}
    Xte = prep.transform(te["X"][:, keep]); gte = proto_group(te["X"], cols)
    ytrue = np.where(np.isin(te["family"], unk_f), "UNKNOWN", te["family"])
    is_unk = ytrue == "UNKNOWN"; is_ben = ytrue == "Benign"

    # ---- beta selection by nested proxy-unknown holdout (seed-0 result reused for other seeds)
    bf = out / "open" / f"beta_{fold}.json"
    if bf.exists():
        beta = json.load(open(bf))["beta"]
    else:
        beta = select_beta(X, y, classes, cfg, seed=0); save_json(dict(beta=beta), bf)

    # ---- SAFE-IoMT core
    t0 = time.time()
    net, valf1, ep = train_mlp(X["train"], y["train"], X["val"], y["val"], k, seed, cfg)
    L = {p: mlp_forward(net, X[p]) for p in X}; Lte, Zte = mlp_forward(net, Xte)
    P = {p: softmax(L[p][0]) for p in L}; Pte = softmax(Lte)
    pred = {p: P[p].argmax(1) for p in P}; pred_te = Pte.argmax(1)
    maha = ClassMaha().fit(L["train"][1], y["train"], range(k), seed=seed)
    bidx = classes.index("Benign")
    bmaha = ClassMaha().fit(L["train"][1], y["train"], [bidx], seed=seed)    # draft: benign-only reference
    raw = {}
    def scores(Pm, Lm, Zm):
        return dict(U=entropy_norm(Pm), A=maha.score(Zm), AB=bmaha.score(Zm),
                    MSP=1 - Pm.max(1), Energy=-np.log(np.exp(Lm - Lm.max(1, keepdims=True)).sum(1)) - Lm.max(1))
    S = {p: scores(P[p], L[p][0], L[p][1]) for p in ["val", "cal"]}; Ste = scores(Pte, Lte, Zte)
    nU, nA, nAB = Robust().fit(S["val"]["U"]), Robust().fit(S["val"]["A"]), Robust().fit(S["val"]["AB"])
    def fuse(s, b): return b * nU(s["U"]) + (1 - b) * nA(s["A"])
    for p in ["cal"]: S[p]["SAFE"] = fuse(S[p], beta)
    Ste["SAFE"] = fuse(Ste, beta)
    t_safe = time.time() - t0

    # ---- other novelty scores (all share the same MLP classifier and conformal rule unless noted)
    t1 = time.time()
    ae = train_ae(X["train"], X["val"], seed, cfg)
    S["cal"]["AE"] = ae_score(ae, X["cal"]); Ste["AE"] = ae_score(ae, Xte)
    sv = train_svdd(X["train"], X["val"], seed, cfg)
    S["cal"]["DeepSVDD"] = svdd_score(sv, X["cal"]); Ste["DeepSVDD"] = svdd_score(sv, Xte)
    rs = np.random.default_rng(seed); sub = rs.choice(len(X["train"]), min(100000, len(X["train"])), replace=False)
    iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(X["train"][sub])
    S["cal"]["IsoForest"] = -iso.score_samples(X["cal"]); Ste["IsoForest"] = -iso.score_samples(Xte)
    # tree classifiers with max-probability rejection (their own predictions)
    trees = {}
    rf = RandomForestClassifier(100, n_jobs=-1, random_state=seed).fit(X["train"], y["train"])
    xg = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist",
                           n_jobs=-1, random_state=seed).fit(X["train"], y["train"])
    for nm, m in [("RF-MSP", rf), ("XGB-MSP", xg)]:
        pc, pt = m.predict_proba(X["cal"]), m.predict_proba(Xte)
        trees[nm] = (pc.argmax(1), pt.argmax(1)); S["cal"][nm] = 1 - pc.max(1); Ste[nm] = 1 - pt.max(1)
    t_base = time.time() - t1

    # ---- evaluate every method
    methods = ["SAFE", "U", "A", "MSP", "Energy", "AE", "DeepSVDD", "IsoForest", "RF-MSP", "XGB-MSP", "AB"]
    res = dict(backend=BACKEND, fold=fold, seed=seed, unknown=unk_f, known=classes, beta=beta, mlp_val_macro_f1=valf1,
               mlp_epochs=ep, n_test=int(len(ytrue)), n_unknown=int(is_unk.sum()), n_benign=int(is_ben.sum()),
               seconds_safe=t_safe, seconds_baselines=t_base, methods={})
    katt = ~is_unk & ~is_ben
    res["mlp_known_attack_acc_closed"] = float((np.array(classes)[pred_te][katt] == ytrue[katt]).mean()) if katt.any() else None
    for mth in methods:
        if mth in trees: pc, pt = trees[mth]
        else: pc, pt = pred["cal"], pred_te
        sc, st = S["cal"][mth] if mth != "AB" else S["cal"]["AB"], Ste[mth]
        if mth in ("U", "A"):
            sc = (nU if mth == "U" else nA)(S["cal"][mth]); st = (nU if mth == "U" else nA)(Ste[mth])
        r = dict(unknown_metrics(st, is_unk, is_ben))
        rules = {"class": (pc, pt), "class+protocol": (np.char.add(pc.astype(str), g["cal"]),
                                                       np.char.add(pt.astype(str), gte))}
        if mth == "AB":   # the draft's rule: benign-only calibration of the benign-distance score
            ben_cal = y["cal"] == bidx
            rules = {"benign-only": (np.zeros(ben_cal.sum(), int), np.zeros(len(st), int))}
            sc = sc[ben_cal]
        for rule, (gc, gt) in rules.items():
            pv = mondrian_pvals(sc, gc, st, gt)
            for a in ALPHAS_MAIN:
                r[f"{rule}@{a}"] = decision_metrics(pt, pv <= a, ytrue, classes, gte)
            r[f"{rule}@grid"] = {str(a): dict(benign_false_alarm=float((((pv <= a) | (pt != bidx))[is_ben]).mean()),
                                              unknown_recall=float((pv <= a)[is_unk].mean()),
                                              unknown_alerted=float((((pv <= a) | (pt != bidx))[is_unk]).mean()),
                                              known_false_unknown=float((pv <= a)[~is_unk].mean()),
                                              worst_protocol_known_false_unknown=worst_group(pv <= a, ~is_unk, gte))
                                 for a in ALPHA_GRID}
        res["methods"][mth] = r
    # ---- exchangeable reference: calibrate on half of the test known rows, evaluate on the other half
    known_te = np.where(~is_unk)[0]; rr = np.random.default_rng(seed).permutation(known_te)
    A_, B_ = rr[:len(rr) // 2], rr[len(rr) // 2:]
    pv = mondrian_pvals(Ste["SAFE"][A_], pred_te[A_].astype(str), Ste["SAFE"][B_], pred_te[B_].astype(str))
    res["exchangeable_reference"] = {str(a): float((pv <= a).mean()) for a in ALPHA_GRID}
    if keep_scores:
        np.savez_compressed(out / "open" / f"scores_{fold}_s{seed}.npz",
                            is_unk=is_unk, is_ben=is_ben, group=gte,
                            **{m: Ste[m].astype(np.float32) for m in methods})
    return res

def worst_group(flag, mask, groups):
    vals = [flag[mask & (groups == gg)].mean() for gg in np.unique(groups[mask]) if (mask & (groups == gg)).sum() >= 100]
    return float(max(vals)) if vals else float("nan")

def select_beta(X, y, classes, cfg, seed=0):
    """For each known attack family f: retrain on known-minus-f, score val rows, AUROC(f vs rest) per beta."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed); aucs = {b: [] for b in BETA_GRID}
    bidx = classes.index("Benign")
    for f in range(len(classes)):
        if f == bidx: continue
        rest = [c for c in range(len(classes)) if c != f]
        def capsub(Xp, yp):
            keep = []
            for c in np.unique(yp):
                m = np.where(yp == c)[0]
                keep.append(m if len(m) <= cfg["beta_cap"] else rng.choice(m, cfg["beta_cap"], replace=False))
            return np.concatenate(keep)
        mtr = capsub(X["train"], y["train"]); mtr = mtr[y["train"][mtr] != f]
        mva = capsub(X["val"], y["val"])
        remap = {c: i for i, c in enumerate(rest)}
        ytr2 = np.array([remap[c] for c in y["train"][mtr]])
        vin = y["val"][mva] != f
        yva2 = np.array([remap[c] for c in y["val"][mva][vin]])
        net, _, _ = train_mlp(X["train"][mtr], ytr2, X["val"][mva][vin], yva2, len(rest), seed, cfg)
        Ltr, Ztr = mlp_forward(net, X["train"][mtr]); Lva, Zva = mlp_forward(net, X["val"][mva])
        mh = ClassMaha().fit(Ztr, ytr2, range(len(rest)))
        U = entropy_norm(softmax(Lva)); A = mh.score(Zva)
        nU, nA = Robust().fit(U[vin]), Robust().fit(A[vin])
        lab = (~vin).astype(int)
        for b in BETA_GRID:
            aucs[b].append(roc_auc_score(lab, b * nU(U) + (1 - b) * nA(A)))
    mean = {b: float(np.mean(v)) for b, v in aucs.items()}
    best = max(mean, key=mean.get)
    log(f"  beta selection (proxy AUROC): {mean} -> beta={best}")
    return best

def stage_open(D, out, cfg):
    (out / "open").mkdir(exist_ok=True)
    for seed in cfg["seeds"]:
        for fold in FOLDS:
            jf = out / "open" / f"{fold}_s{seed}.json"
            if jf.exists(): continue
            log(f"open-set fold={fold} seed={seed} ...")
            t0 = time.time()
            res = openset_job(fold, seed, D, cfg, out, keep_scores=(seed == cfg["seeds"][0]))
            res["seconds_total"] = time.time() - t0
            save_json(res, jf)
            m = res["methods"]["SAFE"]
            log(f"  SAFE AUROC={m['auroc']:.4f} recall@0.05={m['class@0.05']['unknown_recall']:.3f} "
                f"benignFA@0.05={m['class@0.05']['benign_false_alarm']:.4f}  ({res['seconds_total']:.0f}s)")

def stage_efficiency(D, out, cfg):
    f = out / "efficiency.json"
    if f.exists(): log("efficiency: done already"); return
    import pickle as pk
    from sklearn.ensemble import RandomForestClassifier, IsolationForest
    import xgboost as xgb
    tr = D["train"]; cols = list(tr["cols"]); keep = [i for i, c in enumerate(cols) if c not in LEAK_FEATURES]
    prep = Prep().fit(tr["X"][:, keep]); X = prep.transform(tr["X"][:, keep])
    classes = FAMILIES; y = np.array([classes.index(v) for v in tr["family"]])
    rng = np.random.default_rng(0); perm = rng.permutation(len(X))      # shuffle: rows are ordered by file
    X, y = X[perm], y[perm]; va = rng.random(len(X)) < 0.1
    Xt, yt, Xv = X[~va], y[~va], X[va]
    net, _, _ = train_mlp(Xt, yt, Xv, y[va], len(classes), 0, cfg)
    _, Z = mlp_forward(net, Xt[:200000]); maha = ClassMaha().fit(Z, yt[:200000], range(len(classes)))
    xs = X[:4096]
    def safe_pipeline(xb):
        L, Zb = mlp_forward(net, xb); Pb = softmax(L); return entropy_norm(Pb), maha.score(Zb)
    rf = RandomForestClassifier(100, n_jobs=-1, random_state=0).fit(Xt[:300000], yt[:300000])
    xg = xgb.XGBClassifier(n_estimators=300, max_depth=8, tree_method="hist", n_jobs=-1).fit(Xt[:300000], yt[:300000])
    ae = train_ae(Xt[:300000], Xv[:20000], 0, cfg); sv = train_svdd(Xt[:300000], Xv[:20000], 0, cfg)
    iso = IsolationForest(n_estimators=200, random_state=0).fit(Xt[:100000])
    models = {
        "SAFE-IoMT": (safe_pipeline, sum(p.numel() for p in net.parameters()) + maha.mu.size + maha.P.size,
                      len(pk.dumps((net.state_dict(), maha.mu, maha.P)))),
        "RF": (rf.predict_proba, sum(t.tree_.node_count for t in rf.estimators_), len(pk.dumps(rf))),
        "XGBoost": (xg.predict_proba, None, len(pk.dumps(xg))),
        "Autoencoder": (lambda xb: ae_score(ae, xb), sum(p.numel() for p in ae.parameters()), len(pk.dumps(ae.state_dict()))),
        "DeepSVDD": (lambda xb: svdd_score(sv, xb),
                     sum(p.numel() for p in sv[0].parameters()) if BACKEND == "torch" else None,
                     len(pk.dumps(sv[0].state_dict())) if BACKEND == "torch" else None),
        "IsoForest": (iso.score_samples, sum(t.tree_.node_count for t in iso.estimators_), len(pk.dumps(iso))),
    }
    if BACKEND == "torch": torch_setup().set_num_threads(1)
    res = {"backend": BACKEND}
    for nm, (fn, params, size) in models.items():
        fn(xs[:256])
        t = time.perf_counter(); n1 = 500
        for i in range(n1): fn(xs[i:i + 1])
        lat = (time.perf_counter() - t) / n1 * 1e3
        t = time.perf_counter(); reps = 5
        for _ in range(reps): fn(xs)
        thr = reps * len(xs) / (time.perf_counter() - t)
        res[nm] = dict(params_or_nodes=params, model_bytes=size, latency_ms_single=lat, throughput_per_s_batch4096=thr)
        log(f"efficiency {nm}: {res[nm]}")
    try:
        import psutil; res["process_peak_rss_MB"] = psutil.Process().memory_info().rss / 2**20
    except Exception: pass
    res["cpu"] = os.cpu_count(); res["threads_for_latency"] = 1
    save_json(res, f)

def stage_summary(out):
    """Aggregate result files into CSV tables and 300-DPI figures."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    tab = out / "tables"; fig = out / "figures"; tab.mkdir(exist_ok=True); fig.mkdir(exist_ok=True)
    # closed-set
    rows = [json.load(open(f)) for f in glob.glob(str(out / "closed" / "*.json"))]
    if rows:
        c = pd.DataFrame(rows).groupby(["featset", "task", "model"])[["accuracy", "macro_precision", "macro_recall", "macro_f1"]]
        pd.concat([c.mean().add_suffix("_mean"), c.std().add_suffix("_sd")], axis=1).round(4).to_csv(tab / "closed_set.csv")
    # open-set
    R = [json.load(open(f)) for f in sorted(glob.glob(str(out / "open" / "*.json")))
         if not os.path.basename(f).lower().startswith("beta_")]
    R = [r for r in R if "methods" in r]
    if not R: log("summary: no open-set results yet"); return
    flat = []
    for r in R:
        for m, v in r["methods"].items():
            for rule in ["class", "class+protocol", "benign-only"]:
                for a in ALPHAS_MAIN:
                    key = f"{rule}@{a}"
                    if key not in v: continue
                    d = dict(fold=r["fold"], seed=r["seed"], method=m, rule=rule, alpha=a,
                             auroc=v["auroc"], auprc=v["auprc"], tpr5_benign=v["tpr_at_5fpr_benign"],
                             tpr5_known=v["tpr_at_5fpr_known"], beta=r["beta"])
                    d.update({k2: v2 for k2, v2 in v[key].items() if not isinstance(v2, dict)})
                    flat.append(d)
    F = pd.DataFrame(flat); F.to_csv(tab / "open_all_runs.csv", index=False)
    num = [c for c in F.columns if c not in ("fold", "seed", "method", "rule", "alpha")]
    G = F.groupby(["fold", "method", "rule", "alpha"])[num]
    pd.concat([G.mean().add_suffix("_mean"), G.std().add_suffix("_sd")], axis=1).round(4).to_csv(tab / "open_by_fold.csv")
    H = F.groupby(["method", "rule", "alpha"])[num]
    pd.concat([H.mean().add_suffix("_mean"), H.std().add_suffix("_sd")], axis=1).round(4).to_csv(tab / "open_macro.csv")
    # paired bootstrap: SAFE vs each baseline on AUROC (fold-seed pairs)
    base = F[(F.rule == "class") & (F.alpha == 0.05)]
    piv = base.pivot_table(index=["fold", "seed"], columns="method", values="auroc")
    rng = np.random.default_rng(0); boot = {}
    for m in piv.columns:
        if m == "SAFE": continue
        d = (piv["SAFE"] - piv[m]).dropna().to_numpy()
        bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        boot[m] = dict(mean_diff=float(d.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                       safe_wins=int((d > 0).sum()), n=int(len(d)))
    save_json(boot, tab / "paired_bootstrap_auroc.json")
    # calibration curves (realized known false-unknown vs nominal alpha), SAFE
    cal = {"class": [], "class+protocol": []}; exch = []
    for r in R:
        for rule in ["class", "class+protocol"]:
            gr = r["methods"]["SAFE"][f"{rule}@grid"]
            cal[rule].append([gr[str(a)]["known_false_unknown"] for a in ALPHA_GRID])
            cal[rule + "_worst"] = cal.get(rule + "_worst", []) + [[gr[str(a)]["worst_protocol_known_false_unknown"] for a in ALPHA_GRID]]
        exch.append([r["exchangeable_reference"][str(a)] for a in ALPHA_GRID])
    plt.figure(figsize=(3.5, 3.0))
    plt.plot(ALPHA_GRID, ALPHA_GRID, "k:", lw=1, label="Nominal α")
    plt.plot(ALPHA_GRID, np.mean(exch, 0), "o-", ms=3, label="Exchangeable split")
    plt.plot(ALPHA_GRID, np.mean(cal["class"], 0), "s-", ms=3, label="Cross-capture, class-conditional")
    plt.plot(ALPHA_GRID, np.mean(cal["class_worst"], 0), "s--", ms=3, label="  worst protocol")
    plt.plot(ALPHA_GRID, np.mean(cal["class+protocol_worst"], 0), "^--", ms=3, label="  worst protocol, class+protocol")
    plt.xscale("log"); plt.yscale("log"); plt.xlabel("Nominal α"); plt.ylabel("Realized false-unknown rate")
    plt.legend(fontsize=6); plt.tight_layout(); plt.savefig(fig / "fig_calibration.png", dpi=300); plt.close()
    # ROC per fold (seed-0 scores)
    sf = sorted(glob.glob(str(out / "open" / "scores_*.npz")))
    if sf:
        n = len(sf); cols_ = 3; rows_ = int(math.ceil(n / cols_))
        plt.figure(figsize=(7.0, 2.3 * rows_))
        for i, f in enumerate(sf):
            z = np.load(f); ax = plt.subplot(rows_, cols_, i + 1)
            for m, lab in [("SAFE", "SAFE-IoMT"), ("MSP", "MSP"), ("Energy", "Energy"), ("AE", "AE"), ("IsoForest", "iForest")]:
                fpr, tpr, _ = roc_curve(z["is_unk"], z[m]); ax.plot(fpr, tpr, lw=1, label=lab)
            ax.plot([0, 1], [0, 1], "k:", lw=.6)
            ax.set_title(Path(f).stem.replace("scores_", "").replace("_s0", ""), fontsize=8)
            ax.tick_params(labelsize=6)
            if i == 0: ax.legend(fontsize=5)
        plt.tight_layout(); plt.savefig(fig / "fig_roc.png", dpi=300); plt.close()
    # recall vs benign false alarm across alpha (macro over folds)
    plt.figure(figsize=(3.5, 3.0))
    for m, lab in [("SAFE", "SAFE-IoMT"), ("MSP", "MSP"), ("Energy", "Energy"), ("AE", "AE"),
                   ("DeepSVDD", "Deep SVDD"), ("IsoForest", "iForest"), ("RF-MSP", "RF-MSP"), ("XGB-MSP", "XGB-MSP")]:
        fa = np.mean([[r["methods"][m]["class@grid"][str(a)]["benign_false_alarm"] for a in ALPHA_GRID] for r in R], 0)
        rc = np.mean([[r["methods"][m]["class@grid"][str(a)]["unknown_alerted"] for a in ALPHA_GRID] for r in R], 0)
        plt.plot(fa, rc, "o-", ms=2.5, lw=1, label=lab)
    plt.xscale("log"); plt.xlabel("Benign false-alarm rate"); plt.ylabel("Unknown-attack alert rate")
    plt.legend(fontsize=6); plt.tight_layout(); plt.savefig(fig / "fig_tradeoff.png", dpi=300); plt.close()
    log("summary: tables ->", tab, " figures ->", fig)

# ----------------------------------------------------------------------------- main
def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder holding the CICIoMT2024 WiFI_and_MQTT train/ and test/ CSV folders")
    ap.add_argument("--out", default="results", help="output folder (default: ./results)")
    ap.add_argument("--stage", default="all", choices=["all", "audit", "closed", "open", "efficiency", "summary"])
    ap.add_argument("--quick", action="store_true", help="tiny smoke test written to <out>_quick")
    a = ap.parse_args()
    cfg = QUICK if a.quick else CFG
    out = Path(a.out + ("_quick" if a.quick else "")); out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache"; cache.mkdir(exist_ok=True)
    LOG = str(out / "run_log.txt")
    log("=" * 70); log("SAFE-IoMT run", vars(a), cfg); log("backend:", BACKEND)
    stages = ["audit", "closed", "open", "efficiency", "summary"] if a.stage == "all" else [a.stage]
    D = {}
    if any(s != "summary" for s in stages):
        log("loading data (cached after first run) ...")
        D["train"] = load_split(a.data, "train", cfg["train_cap"], cache / "train_cap.npz")
        D["test"] = load_split(a.data, "test", cfg["test_cap"], cache / "test_cap.npz")
        if "audit" in stages or "closed" in stages:
            D["test_full"] = load_split(a.data, "test", None if not a.quick else cfg["test_cap"] * 3,
                                        cache / "test_full.npz")
    for s in stages:
        t0 = time.time(); log(f"---- stage {s}")
        try:
            {"audit": lambda: stage_audit(D, out), "closed": lambda: stage_closed(D, out, cfg),
             "open": lambda: stage_open(D, out, cfg), "efficiency": lambda: stage_efficiency(D, out, cfg),
             "summary": lambda: stage_summary(out)}[s]()
        except Exception:
            log(traceback.format_exc()); log(f"stage {s} FAILED - re-run the same command to resume"); raise
        log(f"---- stage {s} finished in {(time.time() - t0) / 60:.1f} min")
    log("ALL DONE")

if __name__ == "__main__":
    main()
