# BasalNorm

Official code and per-stream evaluation measurements for **BasalNorm: Winner-Discounted Background Normalization for Selective Online EEG-to-Image Retrieval** (*Knowledge-Based Systems*, submitted December 2026).

BasalNorm scores the original decoder winner **before** updating a rolling, winner-discounted background estimator. It operates causally without labels or fitting and preserves the decoder's Top-1 prediction.

## Reproduce from recorded measurements

Run from the repository root with [uv](https://docs.astral.sh/uv/) and Python 3.12. The CPU analysis environment is locked in `uv.lock`. No raw EEG, stimulus images, model weights, or GPU are needed for these commands.

```sh
uv sync --frozen --python 3.12
uv run --frozen python tests/test_stream.py
uv run --frozen python scripts/reproduce.py
uv run --frozen python scripts/statistics_report.py
uv run --frozen python scripts/figures.py
```

Outputs are written under `generated/`. Table 1 aggregates 2,840 matched streams across ten participants and 16 conditions. Expected BasalNorm metrics (in AURC points): **Overall 68.278**, **Mean Regret 0.216**, **Worst Regret 1.099**. See [`docs/reproduction.md`](docs/reproduction.md) for the full evidence map and [`docs/datasets.md`](docs/datasets.md) for upstream datasets and decoder adapters.

## Evaluate a frozen decoder

Each NPZ represents one ordered session with a fixed gallery. Provide `similarity` and `native` arrays (`queries × candidates`), zero-based integer `labels` (used only for evaluation, never seen by BasalNorm), and optionally `auxiliary` (`queries × 200` training image features) plus scalar source-selected norm exponent `p`. Providing `auxiliary` enables all seven comparison baselines. Pass natural sessions in order so state resets between sessions before pooling.

```sh
uv run --frozen python scripts/evaluate.py session1.npz session2.npz
```

For library use, add `src` to `PYTHONPATH`, instantiate `basalnorm.BasalNorm` once per session, and call `step(similarity_row, native_winner_index)` for each query. Higher scores indicate greater confidence. Each instance keeps the last 128 weighted probability rows and cumulative row-scale statistics.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/basalnorm/` | Core `BasalNorm` calibrator, seven comparison baselines, causal controllers, controls, tie-aware metrics, and stream generators |
| `scripts/` | Table/statistic reproduction, plotting, stream replay, transport audit, and single-thread timing scripts |
| `results/` | Verified per-stream and summary CSV measurements with `SHA256SUMS` |
| `config/` | Fixed concept-disjoint split (`source_split.json`), preprocessing, training, and validation configs |
| `bench/` | Decoder training and preprocessing adapters, `ubp-import.patch`, and locked per-model environment specifications |
| `tests/` | Offline unit tests (`test_stream.py`) |
| `docs/` | Evidence map (`reproduction.md`) and upstream dataset/adapter guide (`datasets.md`) |

## License and citation

- Author-owned software is licensed under the [MIT License](LICENSE).
- Author-owned measurement records in `results/` are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (see [`results/README.md`](results/README.md)).
- Third-party repositories, licenses, and pinned commits are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). No third-party source code, raw datasets, copyrighted papers, or pretrained weights are redistributed in this repository.
- Citation metadata is provided in [`CITATION.cff`](CITATION.cff).

## Scope

The `bench/` directory provides training and preprocessing adapters for reproducibility; running full decoder retraining requires obtaining external datasets and upstream repositories separately (see `docs/datasets.md` and `THIRD_PARTY_NOTICES.md`). The locked root environment covers CPU analysis and statistical verification only.
