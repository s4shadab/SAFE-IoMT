"""External validation on IoMT-TrafficData (Areia et al., IEEE Access 2024), IP-Based Flows, pre-processed release.

Same pipeline as revision.py (deduplication, MLP + ten detectors, six calibration rules) applied to a second IoMT
testbed with a different feature set. Families are grouped by mechanism, as in CICIoMT2024:
  Benign (normal) | SlowDoS (slowloris, rudeadyet, slowread, apachekiller) | Recon (netscan)
  Spoofing (arpspoofing) | MQTT (mqttmalaria); CAM overflow is excluded (5 unique training flows after deduplication)
Protocol strata come from the release's one-hot protocol columns (proto_1 = TCP, proto_2 = UDP, proto_3 = ICMP).
Usage: python external.py --flows "<...>/IP-Based/Flows" --out results_ext [--seeds 0,1,2]
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
import safe_iomt as S
import revision as R

FAM = {"normal": "Benign", "slowloris": "SlowDoS", "rudeadyet": "SlowDoS", "slowread": "SlowDoS", "apachekiller": "SlowDoS",
       "netscan": "Recon", "arpspoofing": "Spoofing", "camoverflow": "CAM", "mqttmalaria": "MQTT"}
FAMILIES = ["Benign", "SlowDoS", "Recon", "Spoofing", "MQTT"]
FOLDS = {f: [f] for f in FAMILIES[1:]}


def load(path):
    d = pd.read_csv(path)
    lab = d.pop("traffic").to_numpy(); d.pop("is_attack")
    d = d.rename(columns={"proto_1": "TCP", "proto_2": "UDP", "proto_3": "ICMP"}); d["ARP"] = 0.0
    fam = np.array([FAM[x] for x in lab]); k = fam != "CAM"     # CAM overflow collapses to 5 unique training flows after deduplication
    return dict(X=d.to_numpy(np.float32)[k], family=fam[k], subclass=lab.astype(str)[k], capture=lab.astype(str)[k], cols=np.array(d.columns))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--flows", required=True); ap.add_argument("--out", default="results_ext")
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(); out = Path(a.out); (out / "open").mkdir(parents=True, exist_ok=True); S.LOG = str(out / "run_log.txt")
    S.FAMILIES[:] = FAMILIES; S.FOLDS.clear(); S.FOLDS.update(FOLDS)
    cfg = dict(S.QUICK if a.quick else S.CFG); cfg["seeds"] = [int(x) for x in a.seeds.split(",")]
    D = {"train": load(Path(a.flows) / "IP-Based Flows Pre-Processed Train.csv"),
         "test": load(Path(a.flows) / "IP-Based Flows Pre-Processed Test.csv")}
    if a.quick:
        r = np.random.default_rng(0)
        for s_ in D:
            n = len(D[s_]["X"]); m = np.sort(r.choice(n, n // 4, replace=False))
            D[s_] = {k: (v[m] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in D[s_].items()}
    keep = list(range(len(D["train"]["cols"])))
    D, st = R.dedup_data(D, keep); S.save_json(st, out / "dedup_audit.json"); S.log("external dedup", st)
    for seed in cfg["seeds"]:
        for fold in FOLDS:
            jf = out / "open" / f"{fold}_s{seed}.json"
            if jf.exists(): continue
            t0 = time.time(); S.log(f"external fold={fold} seed={seed}")
            r = R.job(fold, seed, D, cfg, out, keep_scores=(seed == cfg["seeds"][0]))
            r["seconds"] = time.time() - t0; S.save_json(r, jf)
            m = r["methods"]["A"]["class+protocol"]["0.05"]
            S.log(f"  A: AUROC={r['methods']['A']['auroc']:.3f} worst={m['worst_protocol_known_false_unknown']:.3f} "
                  f"recall={m['unknown_recall']:.3f} ({r['seconds']:.0f}s)")
    S.log("ALL DONE")


if __name__ == "__main__":
    main()
