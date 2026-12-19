# Blind-Wayfarer: reproduction

## 1. Research question

Can the released Forest-Pledge simulator and its recovery behaviour be reproduced?

## 2. Motivation

Establish the fixed-30° baseline before interpreting adaptive-turn results. Check stopping rules, tree placement, collision geometry and missed openings.

## 3. Experimental setup

500 saved wall layouts, two independently seeded trials each. Layout seeds are 0–499; noise seed is `100000 + 2*layout + trial`. The main protocol preserves noise-seeded placement of 20 trees. The controlled protocol fixes those trees using `200000 + layout`. Both Forest-Pledge and the released Lévy walk are included. Start: (500, 750), heading 90°; canvas: 1000×1000 pixels.

**Escape:** crossing the destination line or another boundary. **Destination success (arrival):** crossing the goal line, y < 0. **Wrong-boundary exit:** leaving through a side or the bottom; an escape, but not an arrival. **Timeout:** reaching 8,100 controller iterations; the separate 20,000-pixel path cap is also a failure. **Control cycle:** one controller iteration, not measured physical time. Larger recovery angles cost no extra cycles in this simulator. **Paired comparison:** same forest and trial seed; efficiency includes only pairs satisfying the success criterion stated below. A new failure is a trial the baseline completed but the candidate did not.

Path length uses the original reporting convention: integer-truncated travelled pixels, plus remaining y-distance for wrong-boundary exits, then ×0.05 m. Table 1 includes escapes only.

## 4. Methods and controller logic

Forest-Pledge reverses and attempts a 30° clockwise recovery pivot. Accepted turns update the signed turn counter; curved probing reduces it; alignment within 5° resets it. The wrapper preserves the original ordering of sensing and commands, while applying explicit per-cycle stopping rules.

The geometry audit checks recorded full-body poses. The inset check shrinks each side by one pixel (5 cm); it is not a swept-volume certificate. Gap continuations compare a privileged, geometry-informed attempt with normal control over 30 noise trials per opening. Their positions and gap geometry are unavailable to an onboard controller.

## 5. Installation

Tested on Linux with Python 3.12.3. Dependencies are pinned in `requirements.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
unset PYTHONPATH PYTHONHOME  # prevent unrelated ROS/system packages entering this environment
python -m pip install -r requirements.txt
```

The quick demonstration uses included frozen inputs. On its first run it downloads four unchanged simulator files from the pinned upstream commit and checks their SHA-256 hashes. Numerical table regeneration needs no upstream download. Full simulations use the release asset:

```bash
python download_assets.py
# Alternatively, download frozen-inputs.zip from Releases, then:
python download_assets.py --archive /path/to/frozen-inputs.zip
```

Automatic private-release downloading uses an authenticated GitHub CLI (`gh`); manual download needs only your browser. Both routes check the archive and every extracted file against `configs/assets.json`. No original workspace or sibling repository is required.

## 6. Quick start

```bash
python run_experiment.py --quick
python tests/test_geometry.py
```

The quick run checks 12 baseline outcomes: three saved layouts × two algorithms × two tree protocols. Geometry tests cover narrow passages, occlusion and encounter counting.

## 7. Reproducing the reported results

```bash
python reproduce_results.py
python run_experiment.py --full --workers 4
```

The first command regenerates Table 1, horizon and Lévy summaries, the inset audit and gap-replay comparisons from saved outputs. The second reruns the baseline protocols and audits on frozen geometry; it is substantially more expensive. The 4,050-cycle condition is an exact prefix of the primary runs, not an independently simulated trial.

| Report item | Saved evidence | Regenerated output |
|---|---|---|
| Table 1, horizon, Lévy | `results/reference/tables/` | `table_1.csv`, `horizon_sensitivity.csv`, `levy_reproduction.json` |
| Footprint checks | `results/reference/collision_candidates/` | `inset_collision_audit.csv` |
| Gap continuations | `results/reference/followup_gap_cost/` | `gap_replays.csv` |

Outputs are in `results/reproduced/`. These are reconstructed report analyses, checked against the original outputs.

## 8. Main quantitative results

| Trees | Escapes / 1,000 | Arrivals | Other exits | Timeouts | Escape path, mean ± SD (m) |
|---|---:|---:|---:|---:|---:|
| Repositioned | 997 | 967 | 30 | 3 | 80.78 ± 27.35 |
| Fixed | 996 | 966 | 30 | 4 | 80.88 ± 28.52 |

Lévy walk: 334 escapes, 666 timeouts, 67.16 m mean escape path. The published 247.5 m mean was not reproduced. Among paired escapes, non-corner gap attempts saved 3.01 m [95% CI 0.92, 5.32]; corner attempts added 5.56 m [−7.98, 17.66].

## 9. Representative figures

![Gap-replay differences](figures/gap_replays.png)

## 10. Limitations and known discrepancies

The authors’ original seeds and trial-level results were unavailable. “Original” layouts here mean the saved local reproduction layouts, not verified published scenarios. The 8×8-pixel rover represents 0.4×0.4 m at 0.05 m/pixel. The simulator’s point-based collision checks do not certify whole-body clearance. No result establishes a universal reliability guarantee or a reduction in measured robot travel time.

The published 90-second limit was replaced with a controller-iteration budget. Of 1,000 main trials, 967 had possible footprint overlaps; 103 retained an overlap after the inset. Gap effects are offline counterfactuals, not results of a deployable sensing rule. One of 195 selected non-corner situations failed revalidation, leaving 194 tested situations.

## 11. Repository structure

`src/` contains controllers and analysis; `configs/` contains protocols, seeds and provenance; `results/reference/` contains frozen evidence and models; `results/reproduced/` contains regenerated summaries; `figures/` contains plots; `data/` contains small frozen demonstrations. Fresh simulations write to ignored `results/reruns/`. Virtual environments, runtime caches and full input assets are excluded from Git.

## 12. References and acknowledgements

Xu, Y., Zauner, K.-P. and Tarapore, D. (2025). *Blind-Wayfarer: A Minimalist, Probing-Driven Framework for Resilient Navigation in Perception-Degraded Environments.* [Paper](https://arxiv.org/abs/2503.07492); [upstream simulator](https://github.com/Xu-Yanran/blind_wayfarer), commit `ecd1764bcbc4888c280a1c62b4cf1b4c4bb1ab62`.

Research and report: Khushi Mhamane, *Adaptive Recovery Turning in Blind-Wayfarer*, December 2026. Upstream attribution and the unresolved licensing status are recorded in `NOTICE.md` and `LICENSE`. `configs/source_manifest.json` maps archived source files to this package; `configs/identifier_mapping.json` preserves historical experiment names.

## 13. Related experiment repositories

- [Blind-wayfarer-reproduction](https://github.com/Ishwaltz/Blind-wayfarer-reproduction)
- [Blind-wayfarer-feedback-rules](https://github.com/Ishwaltz/Blind-wayfarer-feedback-rules)
- [Blind-wayfarer-adaptation-analysis](https://github.com/Ishwaltz/Blind-wayfarer-adaptation-analysis)
- [Blind-wayfarer-evolved-turning](https://github.com/Ishwaltz/Blind-wayfarer-evolved-turning)
