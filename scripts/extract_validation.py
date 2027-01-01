"""Purpose: Extract source-validation embeddings and verify frozen weights against archived logits.
Key parameters: up to 4 repeats per image; k=16 is used for cross-image concept analysis only.
"""
import json,hashlib,sys
from pathlib import Path
import torch,numpy as np
from torch.nn.functional import normalize
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench.worker import build,waveform
root=Path(__file__).resolve().parents[1]
cfg=json.loads((root/'config/val165.json').read_text())
out=root/cfg['out']
out.mkdir(parents=True,exist_ok=True)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

@torch.inference_mode()
def run(name):
    """Preserve the source-validation split, image order, and batching."""
    path=root/cfg['split']
    s=json.loads(path.read_text())
    ids=np.sort(s['source_val_images']).reshape(cfg['classes'],cfg['pictures']).T.copy()
    assert set(ids.ravel()).isdisjoint(s['training_images'])
    assert (ids//cfg['pictures']==ids[0]//cfg['pictures']).all()
    v=normalize(torch.load(root/cfg['image'],map_location='cpu',weights_only=True)['img_features'][ids].float(),dim=-1)
    for i in range(cfg['subjects']):
        sub=f'sub-{i+1:02}'
        file=f'{name}-{sub}.npz'
        weight=root/cfg['weights']/name/(sub+'.pt')
        dest=out/file
        ref=np.load(root/cfg['archive']/file)
        assert sha(path)==ref['split_sha256'] and sha(weight)==ref['weight_sha256'] and np.array_equal(ids,ref['image_ids'])
        if dest.exists():continue
        device=torch.device('cuda',i%torch.cuda.device_count())
        model,_=build(name,device,weight)
        raw=waveform(root/cfg['raw']/sub/cfg['wave'],tuple(cfg['shape']))
        x=torch.from_numpy(raw[ids].astype('f')).to(device)
        data={'v':v.numpy()}
        for k in cfg['ks']:
            if k==1:q=x
            elif k==cfg['shape'][1]:q=x.mean(2)
            else:
                width=k//cfg['shape'][1]
                q=x[:len(x)//width*width].reshape(-1,width,*x.shape[1:]).mean((1,3))
            h=[]
            for b in q.flatten(0,q.ndim-3).split(cfg['batch']):
                h.append(model(b,torch.zeros(len(b),dtype=torch.long,device=device)) if name=='ATM' else model(b))
            h=torch.cat(h).float().reshape(len(q),-1,v.shape[-1])
            if f'logits{k}' in ref:
                l=(h@v.to(device).transpose(1,2)*float(model.logit_scale)).reshape(-1,v.shape[1]).cpu().numpy()
                print(file,k,np.max(abs(l-ref[f'logits{k}'])),flush=True)
                assert np.allclose(l,ref[f'logits{k}'],atol=cfg['atol'])
            data[f'z{k}']=normalize(h,dim=-1).cpu().numpy()
        np.savez(dest,**data)
if __name__ == '__main__':
    run(sys.argv[1])
