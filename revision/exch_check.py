"""Exchangeable split with protocol-only strata for the class distance (seed-0 scores): realised false-unknown per protocol."""
import json, sys, numpy as np, safe_iomt as S
out = {}
for f in S.FOLDS:
    z = np.load(f"{sys.argv[1]}/open/scores_{f}_s0.npz"); k = np.where(~z["is_unk"])[0]
    rr = np.random.default_rng(0).permutation(k); A, B = rr[:len(rr) // 2], rr[len(rr) // 2:]
    g = z["group"]; p = S.mondrian_pvals(z["A"][A], g[A], z["A"][B], g[B]); fl = p <= 0.05
    out[f] = {str(q): dict(n_eval=int((g[B] == q).sum()), n_cal=int((g[A] == q).sum()), rate=round(float(fl[g[B] == q].mean()), 4)) for q in np.unique(g[B])}
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out))
