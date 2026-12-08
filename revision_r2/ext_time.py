"""
R2, Reviewer 1 comment 8: time-disjoint external validation on IoMT-TrafficData (per-capture flow files).

The R1 external validation used the authors' pre-processed train/test files, which split flows at random. Here each
capture file (Normal, ARP, ApacheKiller, Malaria, Netscan, RUDY, SlowLoris, SlowRead; CAM overflow excluded as
before) is kept in flow-log order and cut into contiguous, non-overlapping segments:
    training 0-60% | validation 60-70% | calibration 70-82% | gap 82-85% (discarded) | test 85-100%
so calibration records always precede test records of the same capture and never interleave with them.
Features: the 86 numeric flow statistics of the release (addresses and ports removed) plus the protocol indicator.
Same ten detectors, folds by mechanism (SlowDoS, Recon, Spoofing, MQTT), seeds 0-2. States are written in the
format of r2_run.py, so r2_analysis.py applies unchanged.
Usage: python ext_time.py --flows "<...>/IP-Based/Flows/Datasets" --out results_r2
"""
import argparse, json, time, zipfile
from pathlib import Path
import numpy as np, pandas as pd
import r2_run as Q
S, R = Q.S, Q.R

FILES = {"Normal": ("Benign", "normal"), "ARP": ("Spoofing", "arpspoofing"), "ApacheKiller": ("SlowDoS", "apachekiller"),
         "RUDY": ("SlowDoS", "rudeadyet"), "SlowLoris": ("SlowDoS", "slowloris"), "SlowRead": ("SlowDoS", "slowread"),
         "Netscan": ("Recon", "netscan"), "Malaria": ("MQTT", "mqttmalaria")}
FAMILIES = ["Benign", "SlowDoS", "Recon", "Spoofing", "MQTT"]
CAP = 150000                       # flows kept per capture (evenly thinned, order preserved)
CUTS = dict(train=(0.0, 0.60), val=(0.60, 0.70), cal=(0.70, 0.82), test=(0.85, 1.0))


def load(folder):
    X, fam, sub, cap, pos, cols = [], [], [], [], [], None
    for name, (fa, su) in FILES.items():
        p = Path(folder) / f"{name}.csv"
        if p.exists(): d = pd.read_csv(p, low_memory=False)
        else:
            z = zipfile.ZipFile(Path(folder) / f"{name}.zip"); d = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
        n0 = len(d)
        if n0 > CAP: d = d.iloc[np.linspace(0, n0 - 1, CAP).astype(int)]
        proto = d["proto"].astype(str).str.lower().to_numpy()
        num = d.select_dtypes(include=[np.number]).drop(columns=[c for c in ["id.orig_p", "id.resp_p"] if c in d], errors="ignore")
        if cols is None: cols = list(num.columns)
        x = num[cols].to_numpy(np.float32)
        oh = np.stack([(proto == "tcp"), (proto == "udp"), (proto == "icmp"), np.zeros(len(d), bool)], 1).astype(np.float32)
        X.append(np.hstack([x, oh])); n = len(d); fam += [fa] * n; sub += [su] * n; cap += [name] * n
        pos.append(np.arange(n) / n); S.log(f"  {name}: {n} of {n0} flows")
    return dict(X=np.vstack(X), family=np.array(fam), subclass=np.array(sub), capture=np.array(cap), pos=np.concatenate(pos),
                cols=np.array(cols + ["TCP", "UDP", "ICMP", "ARP"]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--flows", required=True); ap.add_argument("--out", default="results_r2")
    ap.add_argument("--seeds", default="0,1,2"); a = ap.parse_args()
    out = Path(a.out) / "ext_time"; out.mkdir(parents=True, exist_ok=True); S.LOG = str(out / "run_log.txt")
    S.FAMILIES[:] = FAMILIES; S.FOLDS.clear(); S.FOLDS.update({f: [f] for f in FAMILIES[1:]})
    Q.VARIANTS["ext_time"] = dict(drop=[], neardup=False, group=False)
    A = load(a.flows); keep = list(range(len(A["cols"])))
    seg = lambda lo, hi: (A["pos"] >= lo) & (A["pos"] < hi)
    pool = seg(0.0, 0.82); te = seg(0.85, 1.01)
    sub_ = lambda m: {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(A["pos"]) else v) for k, v in A.items()}
    D, st = R.dedup_data({"train": sub_(pool), "test": sub_(te)}, keep); S.save_json(st, out / "dedup_audit.json")
    S.log("ext_time data:", {k: v for k, v in st.items() if not isinstance(v, dict)})
    def split_pool(tr, idx, seed, group):                       # position-based split; identical for every seed
        p = tr["pos"][idx]; I = {k: idx[(p >= lo) & (p < hi)] for k, (lo, hi) in CUTS.items() if k != "test"}
        return I, dict(unit="time segment", cuts={k: list(v) for k, v in CUTS.items()})
    Q.split_pool = split_pool
    for seed in [int(x) for x in a.seeds.split(",")]:
        for fold in S.FOLDS:
            jf = out / f"{fold}_s{seed}.json"
            if jf.exists(): continue
            t0 = time.time(); S.log(f"ext_time fold={fold} seed={seed}")
            r = Q.job("ext_time", fold, seed, D, S.CFG, out, keep); r["seconds"] = time.time() - t0; S.save_json(r, jf)
            S.log(f"  done in {r['seconds']:.0f}s")
    S.log("ALL DONE")


if __name__ == "__main__":
    main()
