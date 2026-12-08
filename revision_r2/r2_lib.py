"""Shared functions for the R2 analyses: load a stored run state, apply a calibration rule, compute rates."""
import json, glob, os
from pathlib import Path
import numpy as np

FOLDS = ["DDoS", "DoS", "Recon", "Spoofing", "MQTT", "TCPIP-Flood"]
MECH = ["Recon", "Spoofing", "MQTT", "TCPIP-Flood"]
SEEDS = [0, 1, 2, 3, 4]
METHODS = ["SAFE", "U", "A", "MSP", "Energy", "AE", "DeepSVDD", "IsoForest", "RF-MSP", "XGB-MSP"]
NAMES = {"A": "Class distance", "SAFE": "Entropy + distance", "U": "Entropy", "MSP": "MSP", "Energy": "Energy",
         "AE": "Autoencoder", "DeepSVDD": "Deep SVDD", "IsoForest": "Isolation Forest", "RF-MSP": "RF-MSP", "XGB-MSP": "XGB-MSP"}
PROTOS = ["TCP", "UDP", "ICMP", "ARP", "Other"]
MIN_GROUP = 50
ALPHAS = [0.01, 0.05, 0.1]


class State:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.classes = [str(c) for c in z["classes"]]; self.methods = [str(m) for m in z["methods"]]
        self.cs, self.ts = z["cal_scores"], z["test_scores"]
        self.cy, self.cpi, self.ccap = z["cal_y"].astype(int), z["cal_proto"].astype(str), z["cal_capture"].astype(str)
        self.ytrue, self.tpi = z["test_ytrue"].astype(str), z["test_proto"].astype(str)
        self.tcap, self.tcl = z["test_capture"].astype(str), z["test_cluster"].astype(int)
        self.pred = {k: (z[f"cal_pred_{k}"].astype(int), z[f"test_pred_{k}"].astype(int)) for k in ["mlp", "rf", "xgb"]}
        self.unk = self.ytrue == "UNKNOWN"; self.ben = self.ytrue == "Benign"; self.known = ~self.unk
        self.katt = self.known & ~self.ben
    def preds(self, m):
        return self.pred["rf" if m == "RF-MSP" else "xgb" if m == "XGB-MSP" else "mlp"]
    def scores(self, m):
        j = self.methods.index(m); return self.cs[:, j].astype(np.float64), self.ts[:, j].astype(np.float64)
    def pred_names(self, m):
        return np.array(self.classes)[self.preds(m)[1]]


def _pv(ref_sorted, s):
    n = len(ref_sorted); return (1 + n - np.searchsorted(ref_sorted, s, side="left")) / (n + 1)


def pvalues(sc, st, pc, pt, gc, gt, rule):
    """rule: 'class' (class-conditional, pooled fallback), 'cp' (class x protocol, pooled fallback),
    'cpH' (class x protocol -> protocol -> pooled; SAFE-IoMT), 'proto' (protocol only).
    Returns p-values and the level used (2 stratum, 1 protocol, 0 pooled)."""
    import pandas as pd
    codes, _ = pd.factorize(np.concatenate([gc, gt])); g1, g2 = codes[:len(gc)], codes[len(gc):]; ng = codes.max() + 1
    if rule == "class": kc, kt = pc.astype(np.int64), pt.astype(np.int64)
    elif rule == "proto": kc, kt = g1, g2
    else: kc, kt = pc.astype(np.int64) * ng + g1, pt.astype(np.int64) * ng + g2
    p = np.empty(len(st)); lvl = np.full(len(st), 2, dtype=np.int8); pooled = np.sort(sc)
    oc = np.argsort(kc, kind="stable"); kcs = kc[oc]; ot = np.argsort(kt, kind="stable"); kts = kt[ot]
    pref = {}
    for u in np.unique(kts):
        lo, hi = np.searchsorted(kts, [u, u + 1]); m = ot[lo:hi]
        a, b = np.searchsorted(kcs, [u, u + 1]); r = np.sort(sc[oc[a:b]]) if b - a >= MIN_GROUP else None
        if r is None:
            r = pooled; lv = 0
            if rule == "cpH":
                g = int(u % ng)
                if g not in pref: pref[g] = np.sort(sc[g1 == g])
                if len(pref[g]) >= MIN_GROUP: r = pref[g]; lv = 1
            lvl[m] = lv
        p[m] = _pv(r, st[m])
    return p, lvl


def rates(S, flag, m, by=None):
    """Error rates of one flag vector. by: protocol labels used for the worst-protocol rate (default: S.tpi)."""
    by = S.tpi if by is None else by; pn = S.pred_names(m)
    r = dict(overall_fu=float(flag[S.known].mean()), recall=float(flag[S.unk].mean()),
             ben_unk=float(flag[S.ben].mean()), ben_katt=float((~flag & (pn != "Benign"))[S.ben].mean()),
             katt_unk=float(flag[S.katt].mean()) if S.katt.any() else np.nan)
    r["benign_fa"] = r["ben_unk"] + r["ben_katt"]
    pr = {}
    for g in PROTOS:
        mk = S.known & (by == g)
        if mk.sum() >= 100: pr[g] = float(flag[mk].mean())
    r["by_proto"] = pr; r["worst"] = max(pr.values()) if pr else np.nan
    r["worst_proto"] = max(pr, key=pr.get) if pr else ""
    return r


def state_path(root, variant, fold, seed):
    return Path(root) / variant / f"state_{fold}_s{seed}.npz"


def available(root, variant):
    import re
    out = []
    for p in sorted(glob.glob(str(Path(root) / variant / "state_*_s*.npz"))):
        m = re.match(r"state_(.+)_s(\d+)\.npz", os.path.basename(p)); out.append((m.group(1), int(m.group(2))))
    return sorted(out, key=lambda x: (x[1], FOLDS.index(x[0]) if x[0] in FOLDS else 99, x[0]))
