"""Purpose: Train upstream retrieval encoders on the fixed concept-disjoint split.
Key parameters: model, subject, batch size, and epochs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from worker import retrieval, waveform


def indices(path):
    """Verify concept disjointness and return training trial indices only."""
    obj = json.loads(path.read_text())
    a,b = [np.array(obj[key]) for key in ('training_images','source_val_images')]
    if (len(a)!=14890 or len(b)!=1650 or set(a//10)&set(b//10)
            or set(b//10)!=set(obj['heldout_concepts'])
            or not np.array_equal(np.sort(np.r_[a,b]),np.arange(16540))):
        raise ValueError('Source train/val split does not satisfy the 1489/165 concept protocol')
    return (a[:,None]*4 + np.arange(4)).ravel()


def train(args, cfg):
    """Train 63-channel models with the shared contrastive loss; smoke mode skips saving weights."""
    split = Path(cfg['split'])
    ids = indices(split)
    device = args.device
    if args.smoke and device != 'cpu':
        raise ValueError('Training smoke check only supports CPU')
    torch.manual_seed(cfg['seed'])
    model = retrieval(args.model,device).to(device).train()
    forward = model
    if device=='cuda' and torch.cuda.device_count()>1:
        forward = torch.nn.DataParallel(model)
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg['lr'])
    if args.smoke:
        eeg = torch.randn(4,63,250)
        image = torch.randn(4,1024)
        text = torch.randn_like(image)
        trials = torch.arange(4)
    else:
        if args.out is None or args.out.exists():
            raise ValueError('Specify a new output checkpoint path')
        file = Path('dataset/Preprocessed_data_250Hz')/args.sub/'preprocessed_eeg_training.npy'
        raw = waveform(file,(16540,4,63,250))
        eeg = torch.from_numpy(raw.reshape(-1,63,250).astype('f')).to(device)
        data = torch.load('dataset/ViT-H-14_features_train.pt',map_location=device,weights_only=True)
        image,text = data['img_features'].float(),data['text_features'].float()
        trials = torch.as_tensor(ids,device=device)
    for epoch in range(1,2 if args.smoke else cfg['epochs']+1):
        torch.manual_seed(cfg['seed']+epoch)
        order = trials[torch.randperm(len(trials),device=device)]
        total = torch.zeros((),device=device)
        for batch in order.split(cfg['batch_size']):
            im = batch if args.smoke else batch//4
            concept = im if args.smoke else im//10
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda' and torch.cuda.is_bf16_supported()):
                h = forward(eeg[batch],torch.zeros_like(batch)) if args.model=='ATM' else forward(eeg[batch])
            w = cfg['text_weight']
            loss = (1-w)*model.loss_func(h.float(),image[im],model.logit_scale)
            loss += w*model.loss_func(h.float(),text[concept],model.logit_scale)
            loss.backward()
            optimizer.step()
            total += loss.detach()*len(batch)
        if not torch.isfinite(total):
            raise RuntimeError('Non-finite loss encountered')
        print(args.model,epoch,float(total/len(trials)),flush=True)
    if not args.smoke:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        tmp = args.out.with_suffix('.partial')
        torch.save(dict(model=model.cpu().state_dict(),subject=args.sub,epoch=epoch,
                        config=cfg,split_sha256=hashlib.sha256(split.read_bytes()).hexdigest()),tmp)
        tmp.replace(args.out)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model',choices=['ATM','NICE','EEGConformer'],required=True)
    p.add_argument('--sub',required=True)
    p.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1] / 'config/train.json')
    p.add_argument('--out',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    train(args,json.loads(args.config.read_text()))
