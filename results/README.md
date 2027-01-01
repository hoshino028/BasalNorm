# Measurement records

Author-owned measurement records in `results/` are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please attribute Jiawei Song, Jinyang Li, and Yingxia Yu, identify the BasalNorm release version, link to the license, and indicate any modifications. This notice does not grant rights to third-party datasets, model weights, or stimulus images.

Verify file integrity from the repository root with:

```sh
sha256sum -c results/SHA256SUMS
```

## File reference

- `main.csv` — One row per stream (`2,840` rows). Key: `condition`, `subject`, `model`, `k`, `seed`, `session`. `k` is trial count, `n` is query count, and `-1` denotes a pooled or inapplicable index. `subject` is a study-local integer key required for paired bootstrap analysis. Eight method columns store AURC in points (lower is better).
- `variants.csv` and `ablation_raw.csv` — Share the `main.csv` stream key. `Scale` uses no history, `Uncapped` uses ungated history, `Row` discounts the whole row, and `Common` uses a common denominator. `L` and `U` denote gated and ungated window variants. Five random controls relocate the winner discount. `replay_keys.csv` independently cross-checks the frozen run. `baseline_subjects.csv`, `core_cells.csv`, and `main8_cells.csv` are reference aggregates.
- `scale_validation.csv` — Validation sweep (`5,850` rows) selecting the effective history scales (`60`, `40`, `60`) for NNN, Sinkhorn, and DBSN.
- `scale_streams.csv` — Per-stream AURC records (`2,840` rows) for the six extra baseline scale variants (`NNN_60`, `NNN_Nscale`, `Sinkhorn_40`, `Sinkhorn_Nscale`, `DBSN_60`, `DBSN_Nscale`), keyed to `main.csv`.
- `scale_test.csv` — Per-stream adaptive-scale ablation (`2,840` rows) comparing `Fixed`, `Readout`, and `BasalNorm` alongside `gamma` and activation rate.
- `task1_raw.csv` — Varies the number of distinct targets `S` at fixed stream length `N` (`m` is repetition count). `task2_raw.csv` stores constant-weight controls. `acc` and `top1` are fractions.
- `background.csv` — Stream-level error diagnostics. `CF` restores weight for incorrect winners (its AURCs are fractions). Correct weight share is `correct_removed / sum_removed` before averaging.
- `online.csv` and `segments.csv` — Counts and scores by controller and target coverage. `K` is the common accepted count and `errorsK` counts errors at that count. Compute risk as total errors divided by total accepted within participant and setting. `phase.csv` breaks out successive Burst phases.
- `transfer.csv` — Paired THINGS-EEG1 and THINGS-MEG measurements in AURC points.
- `development.csv` — Development configuration records (`5,895` rows), including fold averages where indicated.
- `fixed.csv` — Fixed-vector control (`200` rows across four flow types).
- `latency.csv` — Recorded single-thread timing (`32` rows: median/mean/p95 ms and queries per second).
- `temp14_cells.csv` and `temp14_bootstrap.csv` — Reference cell summaries and bootstrap uncertainty tables for the 14-method scale comparison, verified directly against `main.csv` and `scale_streams.csv`.

See [`docs/reproduction.md`](../docs/reproduction.md) for exact aggregation rules, bootstrap seeds, and scripts.
