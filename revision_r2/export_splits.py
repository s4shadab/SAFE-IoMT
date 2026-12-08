"""R2, comment 9: export the split IDs of every fold and seed from the stored run states.
Indices refer to rows of the deduplicated training pool (revision.dedup_data applied to train_cap.npz).
Usage: python export_splits.py --root results_r2 --variant base --out released_results_r2/splits"""
import argparse, glob, os
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--variant", default="base"); ap.add_argument("--out", required=True)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for p in sorted(glob.glob(str(Path(a.root) / a.variant / "state_*_s*.npz"))):
    z = np.load(p); name = os.path.basename(p).replace("state_", "split_")
    np.savez_compressed(out / name, train_index=z["train_index"], val_index=z["val_index"], cal_index=z["cal_index"],
                        test_capture=z["test_capture"], test_cluster=z["test_cluster"])
    print(name, len(z["train_index"]), len(z["val_index"]), len(z["cal_index"]))
