# Third-Party Notices

This repository redistributes **only** author-owned code, configuration, lockfiles, and measurement tables. No third-party source code, raw datasets, copyrighted publications, or pretrained weights are bundled here.

## Upstream decoder repositories (external; referenced by `bench/`)

| Project | Official repository | Pinned commit | License | Integration |
| --- | --- | --- | --- | --- |
| EEG_Image_decode (ATM, NICE) | https://github.com/dongyangli-del/EEG_Image_decode | `49cb3a2` | MIT | External checkout under `bench/EEG_Image_decode` |
| NeuroBridge | https://github.com/feroooooo/NeuroBridge | `637ec78` | MIT | External checkout under `bench/NeuroBridge` |
| Uncertainty-aware-Blur-Prior (UBP) | https://github.com/HaitaoWuTJU/Uncertainty-aware-Blur-Prior | `2e513ae` | Apache-2.0 | External checkout under `bench/UBP` + `bench/ubp-import.patch` |
| EEG-Conformer | https://github.com/eeyhsong/EEG-Conformer | `9ae149b` | **GPL-3.0** | External checkout only; **not** bundled or linked into MIT code |

Note: `bench/ubp-import.patch` is a minimal diff relocating `device = get_device('auto')` into `main()` to prevent CUDA initialization at import time.

## Comparison baseline references (not vendored)

The baseline implementations in `src/basalnorm/baselines.py` are clean, independent re-implementations written from the published algorithms and protocol documentation. The original upstream repositories are listed for attribution and reference:

| Method / Repository | Official repository | Reference commit | Detected license |
| --- | --- | --- | --- |
| MaxLogit-pNorm (`FixSelectiveClassification`) | https://github.com/lfpc/FixSelectiveClassification | `edc274e` | MIT |
| Temperature Scaling (`temperature_scaling`) | https://github.com/gpleiss/temperature_scaling | `ce1154e` | MIT |
| Selective Classification Under Distribution Shifts | https://github.com/sun-umn/sc_with_distshift | `2595162` | None (no LICENSE file; not redistributed) |
| QB-Norm (`qb-norm`) | https://github.com/ioanacroi/qb-norm | `76d4d90` | MIT |
| Nearest Neighbor Normalization (`nnn`) | https://github.com/multimodal-interpretability/nnn | `cea80de` | MIT |
| DBSN (`DBSN`) | https://github.com/ppanzx/DBSN | `b27d85c` | None (no LICENSE file; not redistributed) |
| SATTC (`SATTC-CVPR2026`) | https://github.com/QunjieHuang/SATTC-CVPR2026 | `617cba6` | MIT |

## Datasets

All external datasets (THINGS-EEG2, THINGS-EEG1, THINGS-MEG, Flickr30k, COCO) remain governed by their original licenses and terms of use; see [`docs/datasets.md`](docs/datasets.md).
