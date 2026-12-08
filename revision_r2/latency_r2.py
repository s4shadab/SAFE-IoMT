"""
SAFE-IoMT, revision R2, Reviewer 1 comment 7: latency and throughput re-measurement.

Usage (the cache is written by the first stage of safe_iomt.py):

    python revision_r2/latency_r2.py --cache results/cache --out results/latency_r2

What it does
  * trains the same six models as the original efficiency stage (same data slices and seeds), using all cores;
    if the run is interrupted, run the same command again: detectors already timed are kept
    (<out>/partial.json) and only the training step is repeated;
  * times every model on ONE thread (PyTorch, BLAS and the tree libraries are all pinned to one thread);
  * single-record latency: WARMUP warm-up calls, then REPS repetitions of N_SINGLE single-record calls;
  * batched throughput: BATCH_WARMUP warm-up batches, then REPS batches of BATCH records;
  * reports mean, standard deviation and 95% confidence interval (t-interval over the REPS repetitions),
    plus median and 95th percentile of the individual single-record calls;
  * writes latency_r2.json, latency_r2.csv and the CPU model, OS and library versions.
Takes roughly 10-25 minutes on a desktop CPU. Close other programs while it runs.
"""
import argparse, json, os, pickle, platform, sys, time
from pathlib import Path
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "..")): sys.path.insert(0, _p)
import safe_iomt as S

WARMUP, N_SINGLE, REPS = 200, 500, 20
BATCH, BATCH_WARMUP = 4096, 3
T975 = {10: 2.262, 20: 2.093, 30: 2.045}          # two-sided 95% t quantile for REPS - 1 degrees of freedom


def cpu_model():
    try:
        if platform.system() == "Windows":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def summarise(v):
    v = np.asarray(v, float); n = len(v); m = v.mean(); sd = v.std(ddof=1)
    h = T975.get(n, 1.96) * sd / np.sqrt(n)
    return dict(mean=float(m), sd=float(sd), ci95_low=float(m - h), ci95_high=float(m + h))


def train_models(cache, cfg):
    """Identical to stage_efficiency of safe_iomt.py (same slices, same seeds)."""
    from sklearn.ensemble import RandomForestClassifier, IsolationForest
    import xgboost as xgb
    tr = dict(np.load(Path(cache) / "train_cap.npz"))
    cols = list(tr["cols"]); keep = [i for i, c in enumerate(cols) if c not in S.LEAK_FEATURES]
    prep = S.Prep().fit(tr["X"][:, keep]); X = prep.transform(tr["X"][:, keep])
    classes = S.FAMILIES; y = np.array([classes.index(v) for v in tr["family"]])
    rng = np.random.default_rng(0); perm = rng.permutation(len(X))
    X, y, Xraw = X[perm], y[perm], tr["X"][perm]; va = rng.random(len(X)) < 0.1
    Xt, yt, Xv = X[~va], y[~va], X[va]
    S.log("training MLP"); net, _, _ = S.train_mlp(Xt, yt, Xv, y[va], len(classes), 0, cfg)
    _, Z = S.mlp_forward(net, Xt[:200000]); maha = S.ClassMaha().fit(Z, yt[:200000], range(len(classes)))
    S.log("training Random Forest"); rf = RandomForestClassifier(100, n_jobs=-1, random_state=0).fit(Xt[:300000], yt[:300000])
    S.log("training XGBoost")
    xg = xgb.XGBClassifier(n_estimators=300, max_depth=8, tree_method="hist", n_jobs=-1).fit(Xt[:300000], yt[:300000])
    S.log("training autoencoder, Deep SVDD, Isolation Forest")
    ae = S.train_ae(Xt[:300000], Xv[:20000], 0, cfg); sv = S.train_svdd(Xt[:300000], Xv[:20000], 0, cfg)
    iso = IsolationForest(n_estimators=200, random_state=0).fit(Xt[:100000])
    # calibration material for the full decision path (validation rows play the role of the calibration set)
    Lv, Zv = S.mlp_forward(net, Xv); sv_cal = maha.score(Zv); pred_v = Lv.argmax(1)
    g_v = S.proto_group(Xraw[va], cols)
    strata = {}
    for c in np.unique(pred_v):
        for g in np.unique(g_v):
            m = (pred_v == c) & (g_v == g)
            if m.sum() >= S.MIN_GROUP: strata[(int(c), str(g))] = np.sort(sv_cal[m])
    proto = {str(g): np.sort(sv_cal[g_v == g]) for g in np.unique(g_v) if (g_v == g).sum() >= S.MIN_GROUP}
    return dict(net=net, maha=maha, rf=rf, xg=xg, ae=ae, sv=sv, iso=iso, prep=prep, cols=cols, keep=keep,
                strata=strata, proto=proto, pooled=np.sort(sv_cal), xs=X[:BATCH + WARMUP + N_SINGLE].copy(),
                xs_raw=Xraw[:BATCH + WARMUP + N_SINGLE].copy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--out", default="latency_r2")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S.LOG = str(out / "run_log.txt")
    if S.BACKEND != "torch":
        raise SystemExit("PyTorch is not available in this environment; install the packages of requirements.txt first.")
    import torch, sklearn, xgboost
    from threadpoolctl import threadpool_limits
    M = train_models(a.cache, S.CFG)
    net, maha, rf, xg, ae, sv, iso = (M[k] for k in ["net", "maha", "rf", "xg", "ae", "sv", "iso"])

    # ---- one thread everywhere --------------------------------------------------------------------------
    torch.set_num_threads(1)
    S.torch_setup = lambda: torch                  # the original helper reset PyTorch to all cores on every call
    rf.n_jobs = 1; iso.n_jobs = 1; xg.set_params(n_jobs=1)

    P = maha.P; mu = maha.mu
    def distance_vec(Z):                           # same values as ClassMaha.score, written as matrix products
        D = Z[:, None, :] - mu[None, :, :]
        return np.einsum("nkj,nkj->nk", D @ P, D).min(1)
    def default_released(xb):                      # as released: classifier, entropy, class distance
        L, Zb = S.mlp_forward(net, xb); Pb = S.softmax(L); return S.entropy_norm(Pb), maha.score(Zb)
    def default_vec(xb):
        L, Zb = S.mlp_forward(net, xb); return L.argmax(1), distance_vec(Zb)
    cols, keep, prep = M["cols"], M["keep"], M["prep"]
    strata, proto, pooled = M["strata"], M["proto"], M["pooled"]
    def full_path(xraw):                           # raw features -> label or unknown, with the conformal p-value
        xb = prep.transform(xraw[:, keep]); L, Zb = S.mlp_forward(net, xb)
        pred = L.argmax(1); s = distance_vec(Zb); g = S.proto_group(xraw, cols); p = np.empty(len(s))
        for i in range(len(s)):
            ref = strata.get((int(pred[i]), str(g[i])))
            if ref is None: ref = proto.get(str(g[i]), pooled)
            p[i] = (1 + len(ref) - np.searchsorted(ref, s[i], side="left")) / (len(ref) + 1)
        return pred, p
    check = np.abs(distance_vec(S.mlp_forward(net, M["xs"][:512])[1]) - maha.score(S.mlp_forward(net, M["xs"][:512])[1]))
    S.log(f"class distance, matrix form vs released form: max abs difference {check.max():.3e}")

    nparam = sum(p.numel() for p in net.parameters()) + mu.size + P.size
    size = len(pickle.dumps((net.state_dict(), mu, P)))
    models = [
        ("SAFE-IoMT default (MLP + class distance), released code", default_released, M["xs"], nparam, size),
        ("SAFE-IoMT default (MLP + class distance), matrix form", default_vec, M["xs"], nparam, size),
        ("SAFE-IoMT full decision path (preprocessing + MLP + distance + stratum + conformal p-value)",
         full_path, M["xs_raw"], nparam, size),
        ("Autoencoder", lambda xb: S.ae_score(ae, xb), M["xs"], sum(p.numel() for p in ae.parameters()), len(pickle.dumps(ae.state_dict()))),
        ("Deep SVDD", lambda xb: S.svdd_score(sv, xb), M["xs"], sum(p.numel() for p in sv[0].parameters()), len(pickle.dumps(sv[0].state_dict()))),
        ("XGBoost", xg.predict_proba, M["xs"], None, len(pickle.dumps(xg))),
        ("Isolation Forest", iso.score_samples, M["xs"], sum(t.tree_.node_count for t in iso.estimators_), len(pickle.dumps(iso))),
        ("Random Forest", rf.predict_proba, M["xs"], sum(t.tree_.node_count for t in rf.estimators_), len(pickle.dumps(rf))),
    ]
    res = dict(cpu_model=cpu_model(), logical_cpus=os.cpu_count(), os=platform.platform(), python=platform.python_version(),
               torch=torch.__version__, sklearn=sklearn.__version__, xgboost=xgboost.__version__, numpy=np.__version__,
               threads=1, warmup_calls=WARMUP, single_calls_per_repetition=N_SINGLE, repetitions=REPS,
               batch_size=BATCH, batch_warmup=BATCH_WARMUP, timer="time.perf_counter",
               distance_form_max_abs_difference=float(check.max()), models={})
    rf_part = out / "partial.json"
    if rf_part.exists(): res["models"] = json.load(open(rf_part))
    with threadpool_limits(limits=1):
        for nm, fn, xs, params, nbytes in models:
            if nm in res["models"]: S.log("done already:", nm); continue
            S.log("timing", nm)
            for i in range(WARMUP): fn(xs[BATCH + i:BATCH + i + 1])
            rep_ms, calls = [], []
            for r in range(REPS):
                t_rep = 0.0
                for i in range(N_SINGLE):
                    x1 = xs[BATCH + WARMUP + i:BATCH + WARMUP + i + 1]
                    t = time.perf_counter(); fn(x1); dt = time.perf_counter() - t
                    t_rep += dt; calls.append(dt * 1e3)
                rep_ms.append(t_rep / N_SINGLE * 1e3)
            xb = xs[:BATCH]
            for _ in range(BATCH_WARMUP): fn(xb)
            thr = []
            for r in range(REPS):
                t = time.perf_counter(); fn(xb); thr.append(BATCH / (time.perf_counter() - t))
            res["models"][nm] = dict(params_or_nodes=params, model_bytes=nbytes,
                                     latency_ms_single=dict(summarise(rep_ms), median_call=float(np.median(calls)),
                                                            p95_call=float(np.percentile(calls, 95))),
                                     throughput_records_per_s=summarise(thr),
                                     batch_ms_per_record=float(1e3 / np.mean(thr)))
            S.save_json(res["models"], rf_part)
            L_, T_ = res["models"][nm]["latency_ms_single"], res["models"][nm]["throughput_records_per_s"]
            S.log(f"  latency {L_['mean']:.3f} ms [{L_['ci95_low']:.3f}, {L_['ci95_high']:.3f}]  "
                  f"throughput {T_['mean']:,.0f} rec/s [{T_['ci95_low']:,.0f}, {T_['ci95_high']:,.0f}]")
    S.save_json(res, out / "latency_r2.json")
    with open(out / "latency_r2.csv", "w") as f:
        f.write("detector,params_or_nodes,model_bytes,latency_ms_mean,latency_ms_ci_low,latency_ms_ci_high,latency_ms_median,"
                "latency_ms_p95,throughput_mean,throughput_ci_low,throughput_ci_high\n")
        for nm, v in res["models"].items():
            L_, T_ = v["latency_ms_single"], v["throughput_records_per_s"]
            f.write(f"\"{nm}\",{v['params_or_nodes']},{v['model_bytes']},{L_['mean']:.4f},{L_['ci95_low']:.4f},{L_['ci95_high']:.4f},"
                    f"{L_['median_call']:.4f},{L_['p95_call']:.4f},{T_['mean']:.0f},{T_['ci95_low']:.0f},{T_['ci95_high']:.0f}\n")
    S.log("CPU:", res["cpu_model"]); S.log("FINISHED. Results in", str(out), "(latency_r2.json, latency_r2.csv, run_log.txt).")


if __name__ == "__main__":
    main()
