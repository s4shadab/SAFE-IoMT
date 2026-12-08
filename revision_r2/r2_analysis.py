"""
SAFE-IoMT, revision R2: analyses computed from the stored run states of r2_run.py.

  core      rates of every detector under class-conditional, pooled-fallback and SAFE-IoMT rules (all variants)
  strata    stratum sizes, calibration counts, predicted-class accuracy, stratum purity            (comment 4)
  viol      empirical violations of the per-stratum target, by protocol and by capture             (comment 1)
  deploy    monitor-and-recalibrate deployment rule                                                (comment 1)
  noise     protocol-indicator noise: 5-20% of labels flipped or removed; Other merged             (comment 4)
Usage: python r2_analysis.py --root results_r2 --variant base --out out/base [--only core,strata,...]
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r2_lib as L

A05 = 0.05


def bh(p):
    p = np.asarray(p); o = np.argsort(p); n = len(p); adj = np.empty(n)
    adj[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]; return np.minimum(adj, 1)


def core(root, variant, out):
    rows = []
    for f, s in L.available(root, variant):
        S = L.State(L.state_path(root, variant, f, s))
        for m in L.METHODS:
            sc, st = S.scores(m); pc, pt = S.preds(m); au = roc_auc_score(S.unk, st)
            for rule in ["class", "cp", "cpH"]:
                p, lvl = L.pvalues(sc, st, pc, pt, S.cpi, S.tpi, rule)
                for a in L.ALPHAS:
                    r = L.rates(S, p <= a, m); bp = r.pop("by_proto")
                    rows.append(dict(variant=variant, fold=f, seed=s, method=m, rule=rule, alpha=a, auroc=au, n_test=len(st),
                                     n_known=int(S.known.sum()), n_unknown=int(S.unk.sum()), **r, **{f"fu_{g}": v for g, v in bp.items()}))
    d = pd.DataFrame(rows); d.to_csv(out / "core.csv", index=False); return d


def strata(root, variant, out):
    rows, summ = [], []
    for f, s in L.available(root, variant):
        S = L.State(L.state_path(root, variant, f, s)); m = "A"; sc, st = S.scores(m); pc, pt = S.preds(m)
        p, lvl = L.pvalues(sc, st, pc, pt, S.cpi, S.tpi, "cpH"); flag = p <= A05
        ky = np.array([S.classes.index(c) if c in S.classes else -1 for c in S.ytrue])
        kc = np.char.add(np.char.add(pc.astype(str), "|"), S.cpi); kt = np.char.add(np.char.add(pt.astype(str), "|"), S.tpi)
        cal = pd.DataFrame(dict(k=kc, y=S.cy)); n_cal = cal.k.value_counts()
        pur_cal = cal.groupby("k").y.agg(lambda v: v.value_counts().iloc[0] / len(v))
        te = pd.DataFrame(dict(k=kt[S.known], y=ky[S.known], fl=flag[S.known]))
        for k, g in te.groupby("k"):
            c, pi = k.split("|"); n = len(g); kk = int(g.fl.sum())
            rows.append(dict(fold=f, seed=s, stratum=f"{S.classes[int(c)]} x {pi}", pred_class=S.classes[int(c)], protocol=pi,
                             n_cal=int(n_cal.get(k, 0)), n_test_known=n, fu=kk / n, purity_test=float(g.y.value_counts().iloc[0] / n),
                             purity_cal=float(pur_cal.get(k, np.nan)),
                             p_exceed=float(binomtest(kk, n, A05, alternative="greater").pvalue)))
        nc = n_cal.reindex(np.unique(np.r_[kc, kt])).fillna(0)
        summ.append(dict(fold=f, seed=s, n_cal_total=len(sc), n_strata=len(nc), n_strata_ge50=int((nc >= 50).sum()), n_strata_lt50=int((nc < 50).sum()),
                         min_cal_ge50=int(nc[nc >= 50].min()), median_cal_ge50=float(nc[nc >= 50].median()), max_cal=int(nc.max()),
                         cal_records_in_lt50=int(nc[nc < 50].sum()),
                         test_at_protocol_level=int((lvl == 1).sum()), test_at_pooled=int((lvl == 0).sum()), known_at_pooled=int(((lvl == 0) & S.known).sum()),
                         acc_cal=float((pc == S.cy).mean()), acc_test_known=float((pt[S.known] == ky[S.known]).mean()),
                         purity_cal_weighted=float((pur_cal * n_cal.reindex(pur_cal.index)).sum() / n_cal.sum()),
                         **{f"cal_{g}": int((S.cpi == g).sum()) for g in L.PROTOS}, **{f"test_known_{g}": int((S.known & (S.tpi == g)).sum()) for g in L.PROTOS}))
    d = pd.DataFrame(rows); d.to_csv(out / "strata_all.csv", index=False); sm = pd.DataFrame(summ); sm.to_csv(out / "strata_summary.csv", index=False)
    return d, sm


def viol(root, variant, out):
    """Per protocol and per capture: realised false-unknown rate of known traffic, both rules, every detector."""
    rows, caps, st_rows = [], [], []
    for f, s in L.available(root, variant):
        S = L.State(L.state_path(root, variant, f, s))
        for m in L.METHODS:
            sc, st = S.scores(m); pc, pt = S.preds(m)
            for rule in ["class", "cpH"]:
                p, _ = L.pvalues(sc, st, pc, pt, S.cpi, S.tpi, rule)
                for a in L.ALPHAS:
                    fl = p <= a
                    for g in L.PROTOS:
                        mk = S.known & (S.tpi == g); n = int(mk.sum())
                        if n: rows.append(dict(fold=f, seed=s, method=m, rule=rule, alpha=a, protocol=g, n=n, fu=float(fl[mk].mean()),
                                               p_exceed=float(binomtest(int(fl[mk].sum()), n, a, alternative="greater").pvalue)))
                    if a == A05:
                        kt = pt.astype(str) if rule == "class" else np.char.add(np.char.add(pt.astype(str), "|"), S.tpi)
                        g_ = pd.DataFrame(dict(k=kt[S.known], fl=fl[S.known])).groupby("k").fl.agg(["sum", "size"])
                        g_ = g_[g_["size"] >= 100]
                        pe = [binomtest(int(k), int(n), A05, alternative="greater").pvalue for k, n in zip(g_["sum"], g_["size"])]
                        st_rows.append(dict(fold=f, seed=s, method=m, rule=rule, n_strata=len(g_), n_exceed=int((g_["sum"] / g_["size"] > A05).sum()),
                                            n_exceed_bh=int((bh(pe) < 0.05).sum()) if len(pe) else 0))
                        for c in np.unique(S.tcap[S.known]):
                            mk = S.known & (S.tcap == c); caps.append(dict(fold=f, seed=s, method=m, rule=rule, capture=c, n=int(mk.sum()), fu=float(fl[mk].mean())))
    d = pd.DataFrame(rows); d.to_csv(out / "viol_protocol.csv", index=False)
    pd.DataFrame(caps).to_csv(out / "viol_capture.csv", index=False); pd.DataFrame(st_rows).to_csv(out / "viol_strata_counts.csv", index=False)
    return d


def deploy(root, variant, out, audit_frac=0.2):
    """Monitor-and-recalibrate rule. In every test capture the first 20% of blocks (time order) form an audit
    window of verified known traffic. (1) Monitor: per-protocol false-unknown rate on the audit window.
    (2) If the worst protocol exceeds alpha, SAFE-IoMT is recalibrated on the audit window (same class x protocol
    strata and fallback). Rates are reported on the remaining 80% of each capture, before and after."""
    rows = []
    for f, s in L.available(root, variant):
        S = L.State(L.state_path(root, variant, f, s))
        aud = np.zeros(len(S.ytrue), bool)
        for c in np.unique(S.tcap):
            i = np.where(S.tcap == c)[0]; b = S.tcl[i]; ub = np.unique(b); aud[i[np.isin(b, ub[:max(1, int(round(audit_frac * len(ub))))])]] = True
        ev = ~aud
        # rolling recalibration: a known record in block b of a capture is calibrated on the verified known records of the
        # K preceding blocks of the same capture (class x protocol stratum -> protocol -> whole window, minimum 50)
        K = 5; roll = []
        for c in np.unique(S.tcap[S.known]):
            i = np.where((S.tcap == c) & S.known)[0]; ub = np.unique(S.tcl[i])
            for bi in range(K, len(ub)):
                roll.append((i[S.tcl[i] == ub[bi]], i[np.isin(S.tcl[i], ub[bi - K:bi])]))
        ev_roll = np.zeros(len(S.ytrue), bool)
        for cur, _ in roll: ev_roll[cur] = True
        for m in L.METHODS:
            sc, st = S.scores(m); pc, pt = S.preds(m)
            p0, _ = L.pvalues(sc, st, pc, pt, S.cpi, S.tpi, "cpH"); p_roll = p0.copy()
            for cur, ref in roll:
                p_roll[cur], _ = L.pvalues(st[ref], st[cur], pt[ref], pt[cur], S.tpi[ref], S.tpi[cur], "cpH")
            for a in L.ALPHAS:
                def rr(fl):
                    pr = {g: float(fl[ev_roll & (S.tpi == g)].mean()) for g in L.PROTOS if (ev_roll & (S.tpi == g)).sum() >= 100}
                    return dict(overall=float(fl[ev_roll].mean()), worst=max(pr.values()), recall=float((p0 <= a)[S.unk].mean()),
                                ben_unk=float(fl[ev_roll & S.ben].mean()), n_proto_exceed=int(sum(v > a for v in pr.values())), n_proto=len(pr))
                r0, r1 = rr(p0 <= a), rr(p_roll <= a)
                rows.append(dict(fold=f, seed=s, method=m, alpha=a, scope="rolling", triggered=True, audit_worst=np.nan, mon_tp=0, mon_fp=0, mon_fn=0, mon_tn=0,
                                 n_audit=int(ev_roll.sum()), **{f"before_{k}": v for k, v in r0.items()}, **{f"after_{k}": v for k, v in r1.items()}))
            for a in L.ALPHAS:
                fl0 = p0 <= a
                mon = {g: float(fl0[aud & S.known & (S.tpi == g)].mean()) for g in L.PROTOS if (aud & S.known & (S.tpi == g)).sum() >= 100}
                trig = max(mon.values()) > a
                prb = {g: float(fl0[ev & S.known & (S.tpi == g)].mean()) for g in mon if (ev & S.known & (S.tpi == g)).sum() >= 100}
                mtp = sum(mon[g] > a and prb[g] > a for g in prb); mfp = sum(mon[g] > a and prb[g] <= a for g in prb)
                mfn = sum(mon[g] <= a and prb[g] > a for g in prb); mtn = sum(mon[g] <= a and prb[g] <= a for g in prb)
                for scope, am in [("known", aud & S.known), ("benign", aud & S.ben)]:
                    if scope == "known":
                        p1, _ = L.pvalues(st[am], st, pt[am], pt, S.tpi[am], S.tpi, "cpH")
                    else:           # benign-only audit: recalibrate records predicted benign; other strata keep the original calibration
                        pb, _ = L.pvalues(st[am], st, pt[am], pt, S.tpi[am], S.tpi, "cpH")
                        isb = np.array(S.classes)[pt] == "Benign"; p1 = np.where(isb, pb, p0)
                    fl1 = (p1 <= a) if trig else fl0
                    def ev_rates(fl):
                        pr = {g: float(fl[ev & S.known & (S.tpi == g)].mean()) for g in L.PROTOS if (ev & S.known & (S.tpi == g)).sum() >= 100}
                        return dict(overall=float(fl[ev & S.known].mean()), worst=max(pr.values()), recall=float(fl[ev & S.unk].mean()),
                                    ben_unk=float(fl[ev & S.ben].mean()), n_proto_exceed=int(sum(v > a for v in pr.values())), n_proto=len(pr))
                    r0, r1 = ev_rates(fl0), ev_rates(fl1)
                    rows.append(dict(fold=f, seed=s, method=m, alpha=a, scope=scope, triggered=bool(trig), audit_worst=max(mon.values()), mon_tp=mtp, mon_fp=mfp, mon_fn=mfn, mon_tn=mtn,
                                     n_audit=int(am.sum()), **{f"before_{k}": v for k, v in r0.items()}, **{f"after_{k}": v for k, v in r1.items()}))
    d = pd.DataFrame(rows); d.to_csv(out / "deploy.csv", index=False); return d


def noise(root, variant, out, reps=1):
    """Protocol-indicator noise. flip: a share of records gets a different protocol label drawn uniformly from the
    other four strata. remove: the indicator is missing and the record is calibrated class-conditionally.
    where = test (deployment indicator only) or both (calibration and deployment). Rates are scored by TRUE protocol.
    merge_other: the Other stratum is dissolved (its records are calibrated class-conditionally)."""
    rows = []
    for f, s in L.available(root, variant):
        S = L.State(L.state_path(root, variant, f, s)); rng = np.random.default_rng(7000 + 13 * s + (L.FOLDS.index(f) if f in L.FOLDS else 0))
        def corrupt(lab, share, mode):
            lab = lab.copy(); i = np.where(rng.random(len(lab)) < share)[0]
            if mode == "flip":
                P_ = np.array(L.PROTOS); cur = np.searchsorted(np.sort(P_), lab[i]); srt = np.sort(P_)
                lab[i] = srt[(cur + rng.integers(1, len(P_), len(i))) % len(P_)]      # uniform over the other four strata
            else: lab[i] = "NA"
            return lab
        cfgs = [("none", 0.0, "none")] + [(mode, sh, wh) for mode in ["flip", "remove"] for sh in [0.05, 0.10, 0.20] for wh in ["test", "both"]] + [("merge_other", 0.0, "both")]
        for mode, sh, wh in cfgs:
            for rep in range(1 if mode in ("none", "merge_other") else reps):
                if mode == "merge_other": gc = np.where(S.cpi == "Other", "NA", S.cpi); gt = np.where(S.tpi == "Other", "NA", S.tpi)
                elif mode == "none": gc, gt = S.cpi, S.tpi
                else: gt = corrupt(S.tpi, sh, mode); gc = corrupt(S.cpi, sh, mode) if wh == "both" else S.cpi
                for m in L.METHODS:
                    sc, st = S.scores(m); pc, pt = S.preds(m)
                    p, _ = L.pvalues(sc, st, pc, pt, gc, gt, "cpH")
                    if (gt == "NA").any():
                        pcl, _ = L.pvalues(sc, st, pc, pt, gc, gt, "class"); p = np.where(gt == "NA", pcl, p)
                    for a in L.ALPHAS:
                        r = L.rates(S, p <= a, m, by=S.tpi); bp = r.pop("by_proto"); r["worst_excl_other"] = max(v for g, v in bp.items() if g != "Other")
                        rows.append(dict(fold=f, seed=s, rep=rep, method=m, mode=mode, share=sh, where=wh, alpha=a, **r))
    d = pd.DataFrame(rows); d.to_csv(out / "noise.csv", index=False); return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--variant", default="base")
    ap.add_argument("--out", required=True); ap.add_argument("--only", default="core,strata,viol,deploy,noise")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print(a.variant, "runs available:", len(L.available(a.root, a.variant)))
    for step in a.only.split(","):
        globals()[step](a.root, a.variant, out); print("done", step, flush=True)


if __name__ == "__main__":
    main()
