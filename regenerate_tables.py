"""
SAFE-IoMT: one entry point that regenerates every table of the manuscript and supplement (Reviewer 1, comment 9).

    # A. from the raw public data (CICIoMT2024 Wi-Fi/MQTT CSV folders and the IoMT-TrafficData flow folder); many hours
    python regenerate_tables.py --data /path/to/CICIoMT2024 --flows "/path/to/IP-Based/Flows" [--out regenerated]
    # B. from the released per-run result files and an existing cache; minutes
    python regenerate_tables.py --cache <dir with train_cap.npz, test_cap.npz> [--out regenerated]
    # C. from the released per-run result files only (no data needed); about three minutes
    python regenerate_tables.py [--out regenerated]

Mode A (raw data) runs every step:
Step 0  safe_iomt.py --stage audit builds the sampled, capture-tagged cache from the raw CSV files (Table 2);
        revision/revision.py, revision/closed_rev.py and revision/external.py re-run every fold and seed.
Step 1  Tables 3-7 and Supplementary Tables S1-S9 from those per-run files, with revision/aggregate.py and
        revision/ext_agg.py (revision/supp.py lays the supplement out as a document when supp_spec.json is present).
Step 2  Table 8: revision_r2/latency_r2.py re-measures latency and throughput on one CPU thread of this machine.
        Timings depend on the CPU; the values of the manuscript (Intel Core i7-11700) are in
        released_results_r2/latency/. Use --skip-latency to keep the released measurements.
Step 3  R2 analyses (Tables 9-10, S10-S18): revision_r2/r2_run.py re-runs the reference protocol and the four
        sensitivity variants and stores the per-record run states (about 250 MB per variant, not in the repository);
        r2_analysis.py, capture_audit.py, loco.py, closed_r2.py and ext_time.py compute the analysis files.
        Use --skip-r2 to take these from released_results_r2/ instead.
Step 4  Dependence-aware tests (Table 6, Table S12) with revision_r2/stats_r2.py, and the final R2 tables with
        revision_r2/r2_tables.py.
Step 5  Every regenerated CSV is compared with the released copy and the largest absolute difference is printed.

Mode B starts at Step 1 from released_results_revision/ and uses the released R2 files; --states <folder> recomputes
the per-run R2 analysis files from run states written by revision_r2/r2_run.py. Mode C runs Steps 4 and 5 only.
"""
import argparse, os, subprocess, sys
from pathlib import Path
import pandas as pd, numpy as np

ROOT = Path(__file__).resolve().parent
MAP = {  # manuscript item -> released file
    "Table 2": "released_results_revision/cicIoMT2024/dedup_audit.json, closed_dedup_audit.json",
    "Table 3": "released_results_revision/paper_tables_figures/table3_closed.csv",
    "Table 4": "released_results_revision/paper_tables_figures/table4.csv",
    "Table 5, Table 6": "released_results_revision/paper_tables_figures/table5_all_rules.csv",
    "Table 7": "released_results_revision/paper_tables_figures/ext_detectors.csv",
    "Table 8": "released_results_r2/latency/latency_r2.csv",
    "Table S1": "released_results_revision/paper_tables_figures/decomposition_ci.csv",
    "Table S2": "released_results_revision/paper_tables_figures/per_protocol_class_ci.csv",
    "Table S3": "released_results_revision/paper_tables_figures/captures_class_distance_cp.csv, captures_class_distance_class.csv",
    "Table S4": "released_results_revision/paper_tables_figures/../cicIoMT2024/open/beta_<fold>.json",
    "Table S5": "released_results_revision/paper_tables_figures/lw_sensitivity.csv",
    "Table S6": "released_results_revision/paper_tables_figures/violations_summary.csv, violations_all.csv",
    "Table S7": "released_results_revision/paper_tables_figures/fallback_all.csv",
    "Table S8": "released_results_revision/paper_tables_figures/../cicIoMT2024/dedup_audit.json",
    "Table S9": "released_results_revision/paper_tables_figures/ext_rules.csv",
    "Tables 9-10, S13-S18": "released_results_r2/tables/tables.json (from released_results_r2/base, variants)",
    "Table S10, S11": "released_results_r2/audit/capture_audit.csv, loco.csv; released_results_r2/closed42/",
    "Table S12 (and p-values of Table 6)": "released_results_r2/stats/stats_<rule>_vs_<rule>.csv",
    "Split IDs": "released_results_r2/splits/split_<fold>_s<seed>.npz",
    "Calibration counts": "released_results_r2/base/strata_all.csv, strata_summary.csv",
    "Fallback counts": "released_results_revision/paper_tables_figures/fallback_all.csv",
}

def run(cmd):
    print(">>", " ".join(str(c) for c in cmd), flush=True); env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "revision"), str(ROOT / "revision_r2"), os.environ.get("PYTHONPATH", "")]))
    subprocess.run([sys.executable] + [str(c) for c in cmd], check=True, cwd=ROOT, env=env)

def compare(new, old):
    try:
        a, b = pd.read_csv(new), pd.read_csv(old)
        if a.shape != b.shape: return f"shape {a.shape} vs {b.shape}"
        num = a.select_dtypes("number").columns
        d = float(np.nanmax(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float)))) if len(num) else 0.0
        return f"max abs difference {d:.2e}"
    except Exception as e:
        return f"not compared ({type(e).__name__})"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", default=None); ap.add_argument("--out", default="regenerated")
    ap.add_argument("--data", default=None, help="CICIoMT2024 folder with train/ and test/ CSV folders"); ap.add_argument("--flows", default=None)
    ap.add_argument("--flows-captures", default=None, help="IoMT-TrafficData per-capture flow files (default: <flows>/Datasets)")
    ap.add_argument("--states", default=None, help="folder that contains base/state_<fold>_s<seed>.npz written by revision_r2/r2_run.py")
    ap.add_argument("--skip-latency", action="store_true", help="raw-data mode: keep the released latency measurements (Table 8)")
    ap.add_argument("--skip-r2", action="store_true", help="raw-data mode: take the R2 analysis files from released_results_r2/")
    a = ap.parse_args(); out = ROOT / a.out; out.mkdir(exist_ok=True)
    res, ext = "released_results_revision/cicIoMT2024", "released_results_revision/iomt_trafficdata"
    base, variants, latency = "released_results_r2/base", "released_results_r2/variants", "released_results_r2/latency/latency_r2.json"
    if a.data:
        # Step 0: cache and per-run files from the raw public data
        run(["safe_iomt.py", "--data", a.data, "--out", out / "raw", "--stage", "audit"]); a.cache = str(out / "raw" / "cache")
        run(["revision/revision.py", "--cache", a.cache, "--out", out / "rerun"])
        run(["revision/closed_rev.py", "--data", a.data, "--cache", a.cache, "--out", out / "rerun"]); res = out / "rerun"
        if a.flows: run(["revision/external.py", "--flows", a.flows, "--out", out / "rerun_ext"]); ext = out / "rerun_ext"
    if a.cache:
        # Step 1: Tables 3-7 and Supplementary Tables S1-S9
        run(["revision/aggregate.py", "--res", res, "--cache", a.cache, "--out", out / "r1"])
        run(["revision/ext_agg.py", ext, out / "r1"])
        if (out / "r1" / "supp_spec.json").exists():      # layout file of the supplement, when present
            run(["revision/supp.py", out / "r1", out / "r1" / "Supplementary_S1_tables.docx"])
    if a.data and not a.skip_latency:
        # Step 2: Table 8, measured on this machine
        run(["revision_r2/latency_r2.py", "--cache", a.cache, "--out", out / "latency"]); latency = out / "latency" / "latency_r2.json"
    if a.data and not a.skip_r2:
        # Step 3: R2 run states and analysis files from the cache
        for v in ["base", "feat42", "neardup", "group", "strict"]:
            run(["revision_r2/r2_run.py", "--cache", a.cache, "--out", out / "r2_states", "--variant", v])
            if v != "base":
                run(["revision_r2/r2_analysis.py", "--root", out / "r2_states", "--variant", v, "--out", out / "r2_variants" / v, "--only", "core"])
        a.states = str(out / "r2_states")
        run(["revision_r2/capture_audit.py", "--cache", a.cache, "--out", out / "r2_audit"])
        run(["revision_r2/loco.py", "--cache", a.cache, "--out", out / "r2_audit"])
        run(["revision_r2/closed_r2.py", "--data", a.data, "--cache", a.cache, "--out", out / "r2_closed42"])
        if a.flows:
            caps = a.flows_captures or str(Path(a.flows) / "Datasets")
            run(["revision_r2/ext_time.py", "--flows", caps, "--out", out / "r2_states"])
            run(["revision_r2/r2_analysis.py", "--root", out / "r2_states", "--variant", "ext_time", "--out", out / "r2_variants" / "ext_time", "--only", "core"])
        variants = out / "r2_variants"
    # Step 4: dependence-aware tests and final R2 tables
    run(["revision_r2/stats_r2.py", "--counts", Path(res) / "open", "--state",
         "released_results_r2/splits/split_DDoS_s0.npz", "--out", out / "r2_stats"])
    if a.states:                                    # stored run states of revision_r2/r2_run.py (not in the repository: about 250 MB)
        run(["revision_r2/r2_analysis.py", "--root", a.states, "--variant", "base", "--out", out / "r2_base"]); base = out / "r2_base"
        if a.data and not a.skip_r2:
            (out / "r2_variants" / "base").mkdir(parents=True, exist_ok=True)
            pd.read_csv(out / "r2_base" / "core.csv").to_csv(out / "r2_variants" / "base" / "core.csv", index=False)
    run(["revision_r2/r2_tables.py", "--base", base, "--variants", variants, "--latency", latency, "--out", out / "r2_tables"])
    print("\nManuscript item -> released file")
    for k, v in MAP.items(): print(f"  {k:36s} {v}")
    print("\nRegenerated versus released")
    for new in sorted((out / "r1").glob("*.csv")) if a.cache else []:
        old = ROOT / "released_results_revision/paper_tables_figures" / new.name
        if old.exists(): print(f"  {new.name:40s} {compare(new, old)}")
    for new in sorted((out / "r2_stats").glob("*.csv")):
        old = ROOT / "released_results_r2/stats" / new.name
        if old.exists(): print(f"  {new.name:40s} {compare(new, old)}")

if __name__ == "__main__":
    main()
