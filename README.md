# SAFE-IoMT

Code, split IDs, per-run result files and environment for **"SAFE-IoMT: Protocol-Stratified Conformal Calibration for Zero-Day Intrusion Detection in Medical IoT Networks."**

SAFE-IoMT is a calibration layer that turns any novelty score into an abstaining intrusion detector. It calibrates the false-unknown rate separately inside each stratum formed by the predicted class and the dominant transport protocol (Mondrian conformal p-values). The experiments use two public datasets, CICIoMT2024 (Wi-Fi/MQTT CSV release) and IoMT-TrafficData (IP-based flows). Neither dataset is redistributed here.

## 1. What is deposited

| Item | Where |
|---|---|
| Code | `safe_iomt.py` (pipeline and models), `revision/` (deduplicated protocol, Tables 3–7, S1–S9), `revision_r2/` (Tables 8–10, S10–S18) |
| One script that regenerates the tables | `regenerate_tables.py` (Section 4) |
| Split seeds | Seeds 0–4 for the six open-set folds, 0–2 for the closed-set models and for the external validation; fixed in `safe_iomt.py` (`CFG`) |
| Split IDs | `released_results_r2/splits/split_<fold>_s<seed>.npz`: training, validation and calibration record IDs (rows of the deduplicated training pool) and the capture file and block of every test record, for the 30 fold–seed runs |
| Per-run result files | `released_results_revision/cicIoMT2024/open/<fold>_s<seed>.json` and `closed/` (30 open-set and the closed-set runs), `released_results_revision/iomt_trafficdata/open/` (12 runs), `released_results_r2/base/<fold>_s<seed>.json` and `core.csv`, `released_results_r2/variants/<variant>/core.csv` |
| Calibration counts | `released_results_r2/base/strata_all.csv` (calibration and test records of every class × protocol stratum, per fold and seed) and `strata_summary.csv` |
| Fallback counts | `released_results_revision/paper_tables_figures/fallback_all.csv` (per fold, seed and detector) and `S7.csv` |
| Per-block counts for the group-aware tests | `released_results_revision/cicIoMT2024/open/counts_<fold>_s<seed>.npz` |
| Exact environment | `environment_r2_workspace.txt` (machine of the reference run); `released_results_r2/latency/latency_r2.json` (CPU, OS and library versions of the latency and sensitivity runs); `requirements.txt` and `environment.yml` to install |

## 2. Get the data

**CICIoMT2024.** Register and download from the Canadian Institute for Cybersecurity: <https://www.unb.ca/cic/datasets/iomt-dataset-2024.html>. From `WiFI_and_MQTT/attacks/CSV/`, download the `train/` and `test/` folders (51 and 21 CSV files). The Bluetooth data and PCAP files are not needed.

```
CICIoMT2024/
├── train/   (51 files, e.g. Benign_train.pcap.csv, TCP_IP-DDoS-UDP1_train.pcap.csv, ...)
└── test/    (21 files, e.g. Benign_test.pcap.csv, MQTT-Malformed_Data_test.pcap.csv, ...)
```

Files whose names contain `(1)`, which are duplicate browser downloads, are ignored automatically.

**IoMT-TrafficData** (Areia et al., IEEE Access 12, 2024; CC BY 4.0): <https://zenodo.org/records/8116338>. The scripts read the folder `Dataset & Captures/Datasets/IP-Based/Flows`, which holds the pre-processed train and test files, and its subfolder `Datasets` with the per-capture flow files.

## 3. Set up the environment

```bash
conda env create -f environment.yml
conda activate safeiomt
```

or, in an existing Python environment:

```bash
pip install -r requirements.txt
```

The pipeline runs on CPU; no GPU is needed. `environment_r2_workspace.txt` lists the exact versions of the reference run (Python 3.13, PyTorch 2.15 CPU, scikit-learn 1.9, XGBoost 3.4). Every result file records its backend; it must read `"backend": "torch"`. The scikit-learn fallback in `safe_iomt.py` exists only for code testing and must not be used for reported results.

## 4. Regenerate the tables

`regenerate_tables.py` is the single entry point. It has three modes.

```bash
# A. Everything from the raw public data (many hours)
python regenerate_tables.py --data /path/to/CICIoMT2024 --flows "/path/to/Dataset & Captures/Datasets/IP-Based/Flows"

# B. From the released per-run files and an existing cache (minutes)
python regenerate_tables.py --cache regenerated/raw/cache

# C. From the released per-run files only; no data needed (about three minutes)
python regenerate_tables.py
```

**Mode A** builds the sampled, capture-tagged cache from the raw CSV files, re-runs every fold and seed, and then rebuilds:

| Step | Output | Scripts |
|---|---|---|
| 0 | Cache, dataset audit (Table 2), per-run files | `safe_iomt.py --stage audit`, `revision/revision.py`, `revision/closed_rev.py`, `revision/external.py` |
| 1 | Tables 3–7, Supplementary Tables S1–S9, Figures 2–5 | `revision/aggregate.py`, `revision/ext_agg.py` |
| 2 | Table 8 (latency and throughput on one CPU thread) | `revision_r2/latency_r2.py` |
| 3 | Run states and analysis files for Tables 9–10 and S10–S18 | `revision_r2/r2_run.py` (reference run and four variants), `r2_analysis.py`, `capture_audit.py`, `loco.py`, `closed_r2.py`, `ext_time.py` |
| 4 | Dependence-aware tests (p-values of Table 6, Table S12) and the final R2 tables | `revision_r2/stats_r2.py`, `revision_r2/r2_tables.py` |
| 5 | Comparison of every regenerated CSV with the released copy (largest absolute difference) | `regenerate_tables.py` |

Options for Mode A: `--skip-latency` keeps the released latency measurements, and `--skip-r2` takes the Step 3 files from `released_results_r2/`. `--flows-captures` sets the folder of per-capture flow files when it is not `<flows>/Datasets`.

Table 8 is a timing measurement, so its values depend on the CPU. The values of the manuscript were measured on an Intel Core i7-11700 and are in `released_results_r2/latency/`. All other tables are deterministic given the seeds; small differences, typically in the third decimal place, can occur across CPUs and library versions.

**Mode B** starts at Step 1 from `released_results_revision/` and uses the released R2 files. The cache (`train_cap.npz`, `test_cap.npz`) is needed for the group-aware bootstrap. `--states <folder>` recomputes the per-run R2 analysis files from run states written by `revision_r2/r2_run.py`; the states (about 250 MB per variant) are not stored in the repository.

**Mode C** runs Steps 4 and 5 on the released files. It needs only NumPy and pandas, and reproduces the released test statistics exactly.

All runs are resumable: every fold and seed writes its own result file and is skipped when the command is repeated.

## 5. Mapping to the manuscript

| Manuscript item | Released file |
|---|---|
| Table 2 | `released_results_revision/cicIoMT2024/dedup_audit.json`, `closed_dedup_audit.json` |
| Table 3 (rows of this study) | `released_results_revision/paper_tables_figures/table3_closed.csv` |
| Table 4 | `.../paper_tables_figures/table4.csv` |
| Tables 5 and 6 | `.../paper_tables_figures/table5_all_rules.csv`; p-values in `released_results_r2/stats/` |
| Table 7 | `.../paper_tables_figures/ext_detectors.csv` |
| Table 8 | `released_results_r2/latency/latency_r2.csv`, `latency_r2.json` |
| Tables 9 and 10 | `released_results_r2/tables/tables.json` (from `released_results_r2/base/`, `variants/`) |
| Figures 1–5 | `.../paper_tables_figures/fig_iat_per_capture.png`, `fig1_roc.png`, `fig2_protocol_detectors.png`, `fig3_calibration.png`, `fig_cost_curves.png` |
| Supplementary Tables S1–S9 | `.../paper_tables_figures/S1.csv` … `S9.csv` and their source files (`decomposition_ci.csv`, `per_protocol_class_ci.csv`, `captures_class_distance_*.csv`, `lw_sensitivity.csv`, `violations_*.csv`, `fallback_all.csv`, `ext_rules.csv`) |
| Supplementary Tables S10, S11 | `released_results_r2/audit/capture_audit.csv`, `loco.csv`; `released_results_r2/closed42/` |
| Supplementary Table S12 | `released_results_r2/stats/stats_<rule>_vs_<rule>.csv` |
| Supplementary Tables S13–S18, Figure S1 | `released_results_r2/tables/tables.json`, `pareto.csv`, `figS1_pareto.png`; `released_results_r2/variants/` |
| In-text statistics | `.../paper_tables_figures/paper_numbers_rev.txt`, `ext_numbers.txt`; `released_results_r2/tables/tables.json` |

Here `.../paper_tables_figures/` stands for `released_results_revision/paper_tables_figures/`.

## 6. Protocol in brief

- **Data.** The official training captures (51 files) and test captures (21 files) of CICIoMT2024 are kept separate. Training uses at most 25,000 records per attack subclass and all benign records; open-set testing uses at most 20,000 records per attack subclass and all benign records. Exact duplicates are removed within and across the splits.
- **Leakage control.** The IAT feature is excluded from every open-set experiment (44 features) because it encodes capture time. The sensitivity variant `feat42` also removes Rate and Srate.
- **Folds and splits.** Six leave-family-out folds (DDoS, DoS, Recon, Spoofing, MQTT, and all TCP/IP floods) × five seeds. For each fold and seed, the known-family pool is split per subclass into 70% training, 15% validation and 15% calibration.
- **Protocol stratum.** Each record is assigned the dominant protocol among TCP, UDP, ICMP and ARP when that protocol's share is at least 0.5, and Other otherwise.
- **Calibration rules.** Class-conditional; class × protocol with protocol-level fallback (SAFE-IoMT, `class+protocol-H` / `cpH`); class × protocol with pooled fallback (`class+protocol` / `cp`); per-protocol quantile thresholds; class-conditional with per-protocol correction; density-ratio weighted class-conditional; and shift-aware SAFE-IoMT (`class+protocol-H-W`). Strata with fewer than 50 calibration records use the fallback.
- **Default novelty score.** Minimum class-conditional Mahalanobis distance in the 64-dimensional MLP embedding, with a tied Ledoit–Wolf covariance.
- **Sensitivity variants** (`revision_r2/r2_run.py --variant`). `base`, `feat42` (Rate and Srate removed), `neardup` (near-duplicates removed), `group` (capture- and segment-disjoint split), `strict` (all three).

## 7. Repository contents

| Path | Purpose |
|---|---|
| `regenerate_tables.py` | Single entry point (Section 4) |
| `safe_iomt.py` | Data loading and cache, dataset audit, models, novelty scores, conformal calibration |
| `revision/revision.py` | Open-set protocol on deduplicated data: ten detectors × the calibration rules above, error decomposition, per-stratum and per-capture violations, fallback statistics, Ledoit–Wolf sensitivity, β-selection log, per-block counts |
| `revision/closed_rev.py` | Closed-set Table 3 on the full and the deduplicated official test split |
| `revision/external.py`, `revision/ext_agg.py` | External validation on IoMT-TrafficData; Table 7 and Supplementary Table S9 |
| `revision/aggregate.py` | Tables 3–6, Supplementary Tables S1–S8, group-aware bootstrap intervals, Figures 2–5 |
| `revision/fig_iat.py`, `revision/exch_check.py`, `revision/supp.py` | Figure 1; exchangeable split of Section 4.3; layout of the supplement |
| `revision_r2/r2_run.py` | Open-set protocol that stores the per-record state of every fold and seed, for the reference run and the sensitivity variants |
| `revision_r2/r2_analysis.py`, `r2_lib.py`, `r2_tables.py` | Violations per protocol and capture, deployment rule, stratum sizes and purity, protocol-indicator noise, cost-sensitive comparison, sensitivity tables |
| `revision_r2/stats_r2.py` | Capture-block permutation tests, hierarchical bootstrap, Holm adjustment |
| `revision_r2/capture_audit.py`, `loco.py`, `closed_r2.py` | Capture-identity audit of all 45 features; leave-one-capture-out check; closed-set result with 42 features |
| `revision_r2/ext_time.py` | Time-disjoint external validation on the per-capture flow files of IoMT-TrafficData |
| `revision_r2/latency_r2.py` | Single-thread latency and throughput with warm-up, repetitions and confidence intervals |
| `revision_r2/export_splits.py` | Writes the split IDs of every fold and seed |
| `released_results_revision/` | Complete output of the deduplicated run behind Tables 2–7 and S1–S9 |
| `released_results_r2/` | Split IDs, per-run rates, calibration counts, violations, deployment rule, noise, variants, test statistics, latency, audits |
| `archive_original_submission/` | Outputs and helper scripts of the first submitted version. Their numbers do not correspond to the revised manuscript |

## Citation

If you use this code, please cite:

> S. Alam, SAFE-IoMT: Protocol-Stratified Conformal Calibration for Zero-Day Intrusion Detection in Medical IoT Networks (journal details to be added on publication).

## Contact

Shadab Alam, Department of Computer Sciences, College of Engineering and Computer Sciences, Jazan University, Jazan, Saudi Arabia (snafis@jazanu.edu.sa)

## License

Released under the MIT License (see `LICENSE`). CICIoMT2024 is distributed by the Canadian Institute for Cybersecurity under its own terms, and IoMT-TrafficData under CC BY 4.0; this repository does not redistribute either dataset.
