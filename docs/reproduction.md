# Evidence map

Run the four commands in [`README.md`](../README.md) in order. Regenerated tables and plots are written to `generated/`. All numerical thresholds are in AURC points unless a column explicitly denotes a fraction.

| Analysis | Input in `results/` | Output or check |
| --- | --- | --- |
| Main Table 1 and condition results | `main.csv` | `table1.csv` and `conditions.csv`; all 128 condition-by-method means verified against `main8_cells.csv` within `1e-6` (actual max `< 1e-12`) |
| Main component analysis | `ablation_raw.csv`, `main.csv` | `ablations.csv`, `components.csv`, and `core_cells.csv` checks |
| Winner discount and parameter controls | `variants.csv` | `winner_discount.pdf` and `sensitivity.csv` |
| Target recurrence and fixed weights | `task1_raw.csv`, `task2_raw.csv` | `concentration.pdf`, `concentration.csv`, and `constant_weight.csv` |
| Zipf mechanism and restoration | `background.csv` | `background.csv`, `background_ci.csv`, `decomposition.csv`, and `restoration.csv` |
| Online decisions | `online.csv` | `online.csv`, `online_summary.csv`, and `online_pairs.csv` with coverage, error, and common-count risk |
| Neural transfer | `transfer.csv` | `transfer_pairs.csv` |
| Worst-case regret and fresh streams | `main.csv` | `worst_regret_difference.csv`, `mean_regret_difference.csv`, and `fresh.csv` |
| Scale/temperature selection and 14-method controls | `scale_validation.csv`, `scale_streams.csv`, `temp14_cells.csv`, `temp14_bootstrap.csv` | `temperature_selection.csv` and `scale_regret.csv` (224 condition-by-method cells and 112 bootstrap endpoints verified) |
| Adaptive scale ablations and fixed-vector controls | `development.csv`, `scale_test.csv`, `fixed.csv` | `adaptive_scale.csv`, `fixed_vectors.csv`, and `fixed_pairs.csv` |
| Single-thread latency | `latency.csv` | `latency.csv` (recorded measurements; regenerate synthetic timing with `scripts/benchmark.py`) |

## Aggregation and statistical protocol

Within each condition, average each participant's streams first, then average participants equally, and finally average the 16 conditions equally. `Zipf-Fresh` and `Zipf-UBP80` are subsets of the 16 conditions. Resample participants jointly across conditions with seed `42`: use `10,000` draws for main regret and fresh intervals, and `5,000` draws for component, mechanism, and transfer intervals. Recompute the per-condition oracle minimum inside every main regret draw. Never round intermediate values.

The frozen configuration uses `alpha = 1.5`, `window = 128`, prior mass `tau = 8`, exponent `2`, and scale floor `1e-8`. Natural sessions reset history before concatenation. Burst segments share history. Original labels are used only to compute risk. Tied confidence scores are averaged over a uniform random ordering.

## Transport baseline protocol note (Appendix E)

The revised supplementary material (Appendix E, p. 10) matches the executed code in `src/basalnorm/baselines.py`: at each step after the first, Sinkhorn estimates gallery column scaling factors from up to 128 **preceding** queries using ten alternating scaling cycles (regularization `0.01`) and applies the resulting log factors to the current query before normalization. DBSN applies the same procedure augmented with 200 training image features from the matching visual backbone and retains the original gallery columns for scoring. The first query uses no history correction. You can inspect this protocol on a single session cache using `scripts/audit_transport.py`.

## Replaying from local feature banks

To verify `results/main.csv` directly from extracted decoder feature NPZ files (obtained or re-extracted via `bench/`), run:

```sh
uv run --frozen python scripts/replay_main.py /path/to/data_dir --condition N_Clean --model ATM --subject 1 --k 80
```

Expected data layout under `data_dir`: `test200_track1/`, `test200_ubp/`, `high_snr/`, `source_val/`, and `banks/` (`core.npy`, `UBP_intra.npy`).

## Notes on scope

- `development.csv` includes fold-averaged development records where indicated; treat those rows as development summaries rather than test streams.
- `scripts/figures.py` regenerates quantitative figures (`concentration.pdf`, `winner_discount.pdf`), not conceptual schematic diagrams.
- `results/latency.csv` stores the recorded timing measurements from the paper setup; `scripts/benchmark.py` measures protocol overhead on synthetic inputs under single-thread affinity.
