"""
R2, Reviewer 1 comment 5: dependence-aware tests for the calibration-rule comparison.

Input: the per-block count files of the deduplicated revision run (released_results_revision/cicIoMT2024/open/
counts_<fold>_s<seed>.npz; 970 blocks = 21 test captures x blocks of 200 consecutive records) and one stored state
or split file (for the block -> capture map). Every fold and seed scores the SAME test records, so the 30 fold-seed runs are
not independent; the tests below resample or permute test blocks/captures and apply the same draw to every
detector, fold and seed.

  * capture-block permutation test (paired): within each block (or each capture) the two rules' decisions are
    swapped with probability 1/2; statistic = mean over runs of the difference in worst-protocol false-unknown
    rate (or recall). One-sided for the worst-protocol rate, two-sided for recall. B = 9,999.
  * hierarchical bootstrap: captures are resampled with replacement, then blocks within each drawn capture;
    2,000 resamples; percentile 95% CI. A block-only bootstrap (captures fixed) is reported next to it.
  * Holm adjustment over the 10 detectors x 3 alpha levels = 30 per-detector tests.
Usage: python stats_r2.py --counts <open dir> --state <state npz> --out <dir>
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r2_lib as L

B_PERM, B_BOOT = 9999, 2000
RULES = {"class": "class", "pooled": "class+protocol", "safe": "class+protocol-H", "quant": "protocol-quantile",
         "corr": "class+protocol-corr", "wclass": "class-W", "wsafe": "class+protocol-H-W"}
PC = 9      # first per-protocol column in the count arrays: [known_n, known_unk] x 5 protocols


def load(counts_dir, rules, alphas):
    """-> dict rule -> array [alpha, method, run, block, 12]: unk_n, unk_flag, then (known_n, known_unk) x 5."""
    out = {r: [] for r in rules}; runs = []
    for a in alphas:
        for r in rules:
            M = []
            for m in L.METHODS:
                R_ = []
                for s in L.SEEDS:
                    for f in L.FOLDS:
                        z = np.load(Path(counts_dir) / f"counts_{f}_s{s}.npz")
                        c = z[f"{m}__{RULES[r]}__{a}"]
                        R_.append(np.concatenate([c[:, 5:7], c[:, PC:PC + 10]], 1))
                M.append(np.stack(R_))
            out[r].append(np.stack(M))
    for s in L.SEEDS:
        for f in L.FOLDS: runs.append((f, s))
    return {r: np.stack(v).astype(np.float32) for r, v in out.items()}, runs


def worst(S, elig):
    """S [..., 12] block-summed counts -> worst-protocol FU over eligible protocols. elig [..., 5] bool."""
    n = S[..., 2::2]; k = S[..., 3::2]
    with np.errstate(invalid="ignore", divide="ignore"): r = np.where(elig & (n > 0), k / n, -np.inf)
    return r.max(-1)


def recall(S):
    with np.errstate(invalid="ignore", divide="ignore"): return S[..., 1] / S[..., 0]


def wsum(W, C):
    """W [B, block] weights, C [alpha, method, run, block, 12] -> [B, alpha, method, run, 12]."""
    sh = C.shape; M = np.moveaxis(C, 3, 0).reshape(sh[3], -1)
    return (W.astype(np.float32) @ M.astype(np.float32)).reshape((len(W),) + sh[:3] + (sh[4],)).astype(np.float64)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--counts", required=True); ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.state); cap_of_block = pd.Series(z["test_capture"].astype(str)).groupby(z["test_cluster"].astype(int)).first().to_numpy()
    caps, cap_idx = np.unique(cap_of_block, return_inverse=True); nb = len(cap_of_block)
    alphas = L.ALPHAS; D, runs = load(a.counts, list(RULES), alphas)
    elig = D["class"].sum(-2, dtype=np.float64)[..., 2::2] >= 100                # [alpha, method, run, 5]
    rng = np.random.default_rng(20261127); res = {"n_blocks": int(nb), "n_captures": int(len(caps)), "B_perm": B_PERM, "B_boot": B_BOOT}

    add_mean = lambda X: np.concatenate([X, X.mean(-1, keepdims=True)], -1)
    blocks_of = [np.where(cap_idx == c)[0] for c in range(len(caps))]
    def boot_weights(kind):
        W = np.zeros((B_BOOT, nb), np.float32)
        for b in range(B_BOOT):
            cs = rng.integers(0, len(caps), len(caps)) if kind == "hier" else np.arange(len(caps))
            idx = np.concatenate([rng.choice(blocks_of[c], len(blocks_of[c])) for c in cs]); np.add.at(W[b], idx, 1)
        return W
    WB_ = {k: boot_weights(k) for k in ["hier", "block"]}
    SW_ = {"block": (rng.random((B_PERM, nb)) < 0.5), "capture": (rng.random((B_PERM, len(caps))) < 0.5)[:, cap_idx]}

    comparisons = {"safe_vs_class": ("class", "safe"), "pooled_vs_class": ("class", "pooled"), "safe_vs_pooled": ("pooled", "safe"),
                   "safe_vs_quant": ("quant", "safe"), "safe_vs_corr": ("corr", "safe"), "wsafe_vs_class": ("class", "wsafe"),
                   "quant_vs_class": ("class", "quant"), "corr_vs_class": ("class", "corr"), "wclass_vs_class": ("class", "wclass"),
                   "wsafe_vs_corr": ("corr", "wsafe"), "wsafe_vs_quant": ("quant", "wsafe"), "wsafe_vs_safe": ("safe", "wsafe")}
    for name, (ra, rb) in comparisons.items():
        A, Bc = D[ra], D[rb]; SA, SB = A.sum(-2, dtype=np.float64), Bc.sum(-2, dtype=np.float64)
        obs_w = add_mean((worst(SA, elig) - worst(SB, elig)).mean(-1)); obs_r = add_mean(np.nanmean(recall(SB) - recall(SA), -1))
        P = {}
        for unit, SW in SW_.items():
            ge_w = np.zeros_like(obs_w); ge_r = np.zeros_like(obs_r)
            for c0 in range(0, B_PERM, 500):
                dl = wsum(SW[c0:c0 + 500], Bc - A); A2 = SA[None] + dl; B2 = SB[None] - dl
                w = add_mean((worst(A2, elig[None]) - worst(B2, elig[None])).mean(-1)); r = add_mean(np.nanmean(recall(B2) - recall(A2), -1))
                ge_w += (w >= obs_w[None] - 1e-12).sum(0); ge_r += (np.abs(r) >= np.abs(obs_r[None]) - 1e-12).sum(0)
            P[unit] = dict(p_worst=((1 + ge_w) / (B_PERM + 1)), p_recall=((1 + ge_r) / (B_PERM + 1)))
        boot = {}
        for kind, W in WB_.items():
            acc = {k: [] for k in ["diff_worst", "diff_recall", "worst_a", "worst_b"]}
            for c0 in range(0, B_BOOT, 500):
                A2, B2 = wsum(W[c0:c0 + 500], A), wsum(W[c0:c0 + 500], Bc); el = A2[..., 2::2] >= 100
                wa, wb = worst(A2, el), worst(B2, el); ok = np.isfinite(wa) & np.isfinite(wb)
                wa = np.where(ok, wa, np.nan); wb = np.where(ok, wb, np.nan)
                acc["diff_worst"].append(add_mean(np.nanmean(wa - wb, -1))); acc["diff_recall"].append(add_mean(np.nanmean(recall(B2) - recall(A2), -1)))
                acc["worst_a"].append(add_mean(np.nanmean(wa, -1))); acc["worst_b"].append(add_mean(np.nanmean(wb, -1)))
            boot[kind] = {k: np.nanpercentile(np.concatenate(v), [2.5, 97.5], axis=0) for k, v in acc.items()}
        wa_obs = worst(SA, elig).mean(-1); wb_obs = worst(SB, elig).mean(-1)
        ra_obs = np.nanmean(recall(SA), -1); rb_obs = np.nanmean(recall(SB), -1)
        rows = []
        for i, al in enumerate(alphas):
            for j, m in enumerate(L.METHODS + ["MEAN"]):
                g = lambda X: float(X[i, j]) if j < len(L.METHODS) else float(X[i].mean())
                row = dict(comparison=name, rule_a=ra, rule_b=rb, alpha=al, detector=L.NAMES.get(m, "Mean of ten detectors"),
                           worst_a=g(wa_obs), worst_b=g(wb_obs), diff_worst=float(obs_w[i, j]),
                           recall_a=g(ra_obs), recall_b=g(rb_obs), diff_recall=float(obs_r[i, j]))
                for unit in P:
                    row[f"p_worst_{unit}"] = float(P[unit]["p_worst"][i, j]); row[f"p_recall_{unit}"] = float(P[unit]["p_recall"][i, j])
                for kind in boot:
                    for key in ["diff_worst", "diff_recall", "worst_a", "worst_b"]:
                        row[f"{key}_{kind}_lo"] = float(boot[kind][key][0, i, j]); row[f"{key}_{kind}_hi"] = float(boot[kind][key][1, i, j])
                rows.append(row)
        df = pd.DataFrame(rows)
        # Holm over the 30 per-detector tests (10 detectors x 3 alpha)
        for col in ["p_worst_block", "p_worst_capture", "p_recall_block", "p_recall_capture"]:
            d = df[df.detector != "Mean of ten detectors"]; o = d[col].sort_values(); n = len(o)
            adj = np.maximum.accumulate(np.minimum(1, o.values * (n - np.arange(n)))); df.loc[o.index, col + "_holm"] = adj
        df.to_csv(out / f"stats_{name}.csv", index=False); res[name] = "written"
        mm = df[df.detector == "Mean of ten detectors"]
        print(name); print(mm[["alpha", "worst_a", "worst_b", "diff_worst", "p_worst_block", "p_worst_capture", "diff_worst_hier_lo", "diff_worst_hier_hi",
                               "diff_worst_block_lo", "diff_worst_block_hi", "diff_recall", "p_recall_block", "p_recall_capture", "diff_recall_hier_lo", "diff_recall_hier_hi"]].round(4).to_string(index=False), flush=True)
    json.dump(res, open(out / "stats_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
