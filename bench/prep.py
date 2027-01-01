"""Purpose: Convert upstream preprocessed EEG arrays into worker input NPZ files.
Key parameters: model name, subject ID, output path, or job plan JSON.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def config():
    return json.loads((Path(__file__).resolve().parents[1] / 'config/prep.json').read_text())


def build(model, sub, cfg):
    """NB/UBP official test protocol: mean over all 80 repeats, 17 posterior channels, session id 4."""
    if model == 'NeuroBridge':
        file = Path(cfg['neurobridge']) / f'sub-{sub}' / 'test.npy'
        raw = np.load(file).reshape(200, 80, 63, 250)
        idx = [cfg['channels63'].index(c) for c in cfg['channels17']]
        eeg = raw[:, :, idx, :].mean(1).astype('f')
        sessions = np.full(200, 4, dtype=np.int64)
    elif model == 'UBP':
        file = Path(cfg['whiten']) / f'sub-{sub}' / 'test.pt'
        d = torch.load(file, map_location='cpu', weights_only=False)
        idx = [list(d['ch_names']).index(c) for c in cfg['channels17']]
        eeg = d['eeg'][:, :, idx, :].float().mean(1).numpy()
        sessions = d['session'][:, -1].numpy().astype(np.int64) + 1
    else:
        raise ValueError(model)
    gallery = np.load(cfg['rn50_gallery'], allow_pickle=False)
    return eeg, gallery, np.arange(200), sessions, file


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=('NeuroBridge', 'UBP'))
    p.add_argument('--sub')
    p.add_argument('--out')
    p.add_argument('--plan', help='Generate missing inputs for all NB/UBP jobs in the plan JSON')
    a = p.parse_args()
    if bool(a.plan) == bool(a.model):
        p.error('Specify either --plan or --model/--sub/--out')
    cfg = config()
    if a.plan:
        plan = json.loads(Path(a.plan).read_text())
        jobs = [(j['model'], j['sub'], j['input']) for j in plan['jobs'] if j['model'] in ('NeuroBridge', 'UBP')]
    else:
        jobs = [(a.model, a.sub, a.out)]
    for model, sub, out in jobs:
        out = Path(out)
        if out.exists():
            print('skip', out, flush=True)
            continue
        eeg, gallery, labels, sessions, file = build(model, sub, cfg)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, eeg=eeg, gallery=gallery, labels=labels, sessions=sessions)
        out.with_suffix('.json').write_text(json.dumps({
            'source': str(file), 'sha256': hashlib.sha256(file.read_bytes()).hexdigest(),
            'gallery': cfg['rn50_gallery'], 'channels': cfg['channels17'],
            'note': 'Mean over 80 repeats (official data_average/test_avg protocol); NB=mvnn whitened, UBP=whitened'}, indent=2))
        print(out, eeg.shape, flush=True)


if __name__ == '__main__':
    main()