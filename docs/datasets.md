# Data and dependencies

Obtain raw datasets, pretrained checkpoints, and upstream repositories from their original providers. Follow the license and usage terms attached to each upstream version.

## External datasets

- [THINGS-EEG2](https://osf.io/3jk45/) — 200-image official test set and source development set.
- [THINGS-EEG1](https://openneuro.org/datasets/ds003825) and [THINGS-MEG](https://openneuro.org/datasets/ds004212) — neural transfer benchmarks.
- [Flickr30k](https://shannon.cs.illinois.edu/DenotationGraph/) and [COCO](https://cocodataset.org/) — caption retrieval controls.

No raw EEG/MEG signals, stimulus images, pretrained model checkpoints, copyrighted PDFs, or auxiliary feature arrays are redistributed in this repository.

## Decoder adapters and upstream checkouts

The `bench/` adapters (`prep.py`, `train.py`, `worker.py`) expect the following upstream repositories to be cloned externally under `bench/` (not bundled in this repository; see [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) for licenses and pinned commits):

| Local path expected by `bench/` | Upstream repository | Pinned commit | Notes |
| --- | --- | --- | --- |
| `bench/EEG_Image_decode` | `https://github.com/dongyangli-del/EEG_Image_decode` | `49cb3a2` | Used for ATM and NICE model classes |
| `bench/NeuroBridge` | `https://github.com/feroooooo/NeuroBridge` | `637ec78` | Used for NeuroBridge encoder/projector |
| `bench/UBP` | `https://github.com/HaitaoWuTJU/Uncertainty-aware-Blur-Prior` | `2e513ae` | Apply `bench/ubp-import.patch` after checkout |
| `bench/EEGConformer` | `https://github.com/eeyhsong/EEG-Conformer` | `9ae149b` | **GPL-3.0** — keep external only |

Each model's separate PyTorch environment specification is locked under `bench/envs/{atm,eegconformer,neurobridge,nice,ubp}/{pyproject.toml,uv.lock}`. Run `bench/` scripts from the repository root, because paths in `config/prep.json` and `config/train.json` are resolved relative to the root directory.

## Concept-disjoint split

`config/source_split.json` defines the fixed `1,489` training / `165` held-out concept split (`14,890` / `1,650` images) used across training, source validation, and exponent selection. Keep this file unchanged when reproducing source-selected calibration parameters (`MaxLogit-pNorm` exponent `p` in `{0, ..., 9}` using the four-trial validation set for `k = 80`).

## Feature preparation details

- For `ATM` / `NICE` / `EEGConformer` evaluation exports, normalize each EEG feature row in `float64` and multiply by the transposed gallery. Preserve native logits for Top-1 prediction.
- The DBSN auxiliary bank uses the first 200 training image features from the matching visual backbone, row-normalized.
- `scripts/extract_validation.py` verifies frozen checkpoints and `config/source_split.json` SHA-256 digests against archived source-validation logits before saving embeddings.
- `scripts/high_snr.py` builds session-balanced multi-trial waveform averages for `k < 80` before decoding.
