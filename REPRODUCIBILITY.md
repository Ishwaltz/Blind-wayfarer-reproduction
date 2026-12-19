# Reproducibility record

Verified locally on 20 December 2026 using fresh Python 3.12.3 virtual environments on Linux (AMD Ryzen 7 7435HS, 8 cores / 16 threads). Each repository was installed from its own pinned `requirements.txt`. The later original search ran on Python 3.8.10; this package does not claim bitwise-identical retraining across Python/NumPy versions.

The host exports ROS paths through `PYTHONPATH`. Unsetting `PYTHONPATH` and `PYTHONHOME`, as shown in the README, prevents unrelated host packages from entering the virtual environment. No host ROS packages were changed.

## Verified evidence

| Check | Result |
|---|---|
| Table 1 | Both rows matched, including escape/arrival/timeout counts and path mean/SD |
| Horizon and Lévy summaries | Matched saved per-trial data |
| Gap replays | Both means and layout-bootstrap intervals matched |
| Full-footprint audit | 967 flagged runs; reconstructed inset check reproduced 103 |
| Baseline quick replay | 12 exact saved outcomes across both controllers and tree protocols |
| Recorder/lookup invariance | Six scenarios, each compared with recorder off/on and original/accelerated lookup |
| Geometry tests | Nine original geometric/counting checks passed |

The inset check was reconstructed from 52,762 distinct recorded candidate poses in the 967 flagged runs. It preserves the original intersection function and uses a one-pixel inset. These saved poses are sufficient for the reported endpoint-overlap claim, not for swept-volume clearance.

The complete 6,000 primary/extended baseline simulations and all gap continuations were **not** rerun during packaging. The full-protocol command is supplied; its expensive end-to-end execution is not claimed as a packaging check.

## Verification procedure

`python run_experiment.py --quick` compares outcomes against frozen records and fails on a mismatch. `python reproduce_results.py` rebuilds report tables/figures and checks reported values at their printed precision; original saved confidence limits are checked where supplied. Exact replay checks include cycles, path and terminal coordinates, not just success totals.

`configs/packaging_verification.json` records final commands, exit codes and measured runtimes. Commands were launched from outside the repository to check path independence. Detailed numerical checks are under `results/reproduced/*verification.json`. The expensive `--full` command is provided but is not presented as fully rerun during packaging.

## Data and source integrity

Frozen release assets have an archive SHA-256 and per-file hashes in `configs/assets.json`; the downloader validates both and refuses conflicting overwrites. Smoke/unit-test maps, redundant populations and caches are excluded. `configs/source_manifest.json` records original source hashes and packaged-file hashes; package reconstruction scripts are identified in `configs/packaging_changes.json`.

The original experimental workspaces were read only. A before/after inventory of 88,175 original files found no content, size, modification-time or file-list changes. Virtual environments, Git internals, caches and duplicate archive directories were outside that inventory. No original Git history was imported.

## Interpretation limits

Escape and arrival are different outcomes. Means conditioned on paired successes exclude failures and must be read alongside failure counts. Control cycles are not calibrated seconds. The authors’ original seeds were unavailable, whole-rover clearance is unverified, and the upstream code’s public redistribution licence remains unresolved. See README and NOTICE.

The first simulator run downloads pinned upstream files. If GitHub’s raw-file endpoint fails, the downloader uses GitHub’s contents API for the same commit and verifies the same SHA-256. This addresses connection resets observed during clean-folder installation checks; it does not change experimental code.

Final distribution checks also passed in separate clean folders containing only the Git payload and the downloader patch, using the already-verified dependency environments. Quick demonstrations and table/figure regeneration required neither the original workspace nor the full frozen-input archive. The API fallback was independently exercised for all four upstream files and all checksums matched.
