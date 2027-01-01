"""Purpose: Build frozen retrieval encoders in isolated uv environments and export feature NPZ files.
Key parameters: model, device, checkpoint weights, and input path.
"""
import ast
import hashlib
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import normalize
from einops.layers.torch import Rearrange


def config():
    """Load data paths and degradation settings from config/prep.json."""
    return json.loads((Path(__file__).resolve().parents[1] / 'config/prep.json').read_text())


def retrieval(name, device):
    """Compile upstream model classes only, avoiding CLIP downloads and device init on import."""
    repo = Path('bench/EEG_Image_decode').resolve()
    sys.path.insert(0, str(repo))
    from models.loss import ClipLoss
    from models.subject_layers.Embed import DataEmbedding
    from models.subject_layers.SelfAttention_Family import AttentionLayer, FullAttention
    from models.subject_layers.Transformer_EncDec import Encoder, EncoderLayer
    file = 'contrast_retrieval.py'
    names = ['PatchEmbedding','ResidualAdd','FlattenHead','Enc_eeg','Proj_eeg','NICE']
    if name == 'ATM':
        file = 'ATMS_retrieval.py'
        names = ['Config','iTransformer',*names[:-1],'ATMS']
    if name == 'EEGConformer':
        from braindecode.models import EEGConformer
        names = ['EEGConformer_Encoder']
    path = repo / 'Retrieval' / file
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name in names]
    if [n.name for n in nodes] != names:
        raise ValueError(f'Upstream class definitions changed in {path}')
    scope = globals() | locals()
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    return scope[names[-1]]()


def build(name, device, weights=None):
    """Strictly load each model's EEG encoder and matching image projection head."""
    state = torch.load(weights,map_location='cpu',weights_only=True) if weights else None
    image = nn.Identity()
    if name == 'NeuroBridge':
        sys.path.insert(0,str(Path('bench/NeuroBridge').resolve()))
        from module.eeg_encoder.model import EEGProject
        from module.projector import ProjectorLinear
        model = nn.Sequential(EEGProject(channels_num=17),ProjectorLinear(1024,512))
        image = ProjectorLinear(1024,512)
        if state:
            model[0].load_state_dict(state['model_state_dict'])
            model[1].load_state_dict(state['eeg_projector_state_dict'])
            image.load_state_dict(state['img_projector_state_dict'])
    elif name == 'UBP':
        sys.path.insert(0,str(Path('bench/UBP').resolve()))
        from base.eeg_backbone import EEGProjectLayer
        model = EEGProjectLayer(1024,17,[0,250])
        if state:
            model.load_state_dict({k.removeprefix('brain.'):v for k,v in state['state_dict'].items() if k.startswith('brain.')})
    else:
        model = retrieval(name,device)
        if state:
            model.load_state_dict(state['model'])
    return model.to(device).eval(),image.to(device).eval()


def waveform(file, shape):
    """Memory-map the verified contiguous little-endian float64 block without unpickling the dict."""
    size = int(np.prod(shape)) * 8
    with file.open('rb') as stream:
        header = stream.read(256)
    marker = b'B' + size.to_bytes(4,'little') if size < 2**32 else b'\x8e' + size.to_bytes(8,'little')
    index = header.find(b'\x89' + marker)
    if index < 0 or b'preprocessed_eeg_data' not in header or b'f8' not in header:
        raise ValueError(f'Unsupported THINGS-EEG2 file format: {file}')
    return np.memmap(file,dtype='<f8',mode='r',shape=shape,offset=index+1+len(marker))


def clean_chunks(job, chunk=2048):
    """Yield non-overlapping k-trial average chunks in completion order; only k=80 crosses sessions."""
    sub,k,mode = job['sub'],job['k'],job['mode']
    path = Path(job['order'])
    with path.open() as f:
        rows = list(csv.DictReader(f))
    events = [(int(r['session']),int(r['sample']),int(r['label_index']),int(r['cache_repeat_index'])) for r in rows]
    if (events != sorted(events) or len(events)!=16000 or
        {(y,r) for _,_,y,r in events} != set(np.ndindex(200,80))):
        raise ValueError('Invalid trial ordering or coverage')
    pending,groups = {},[]
    for sid,_,y,r in events:
        ids = pending.setdefault((0 if k==80 else sid,y),[])
        ids.append(r)
        if len(ids)==k:
            groups.append((sid,y,ids.copy()))
            ids.clear()
    if not groups:
        raise ValueError('No complete queries formed')
    file = Path('dataset/Preprocessed_data_250Hz') / sub / 'preprocessed_eeg_test.npy'
    raw = waveform(file,(200,80,63,250))
    if mode=='Clean':
        bad,noise = None,None
    else:
        p = config()['noise']
        bad = np.random.default_rng(p['mask_seed']).permutation(raw.shape[2])[:p['zero'][mode]]
        noise = noise_cache(sub,mode,raw)
    for lo in range(0,len(groups),chunk):
        part = groups[lo:lo+chunk]
        eeg = np.empty((len(part),63,250),dtype='f')
        for i,(_,y,ids) in enumerate(part):
            trials = raw[y,ids]
            if bad is not None:
                trials[:,bad,:] = 0
            eeg[i] = trials.astype('f').mean(0)
            if noise is not None:
                eeg[i] += noise[y,ids].mean(0)
        yield eeg,np.array([g[1] for g in part]),np.array([g[0] for g in part])


def noise_cache(sub, mode, raw):
    """Disk cache for float32 degradation noise shared across k values and chunks."""
    p = config()['noise']
    path = Path('dataset/noise_cache') / f'{sub}-{mode}.npy'
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp = path.with_suffix(f'.{os.getpid()}.partial.npy')
        out = np.lib.format.open_memmap(tmp,mode='w+',dtype='f',shape=raw.shape)
        for y,ny in degrade_labels(raw,mode,p):
            out[y] = ny.astype('f')
            if y % 20 == 19:
                out.flush()
        out.flush()
        del out
        tmp.rename(path)
    return np.load(path,mmap_mode='r')


def degrade_labels(raw, mode, p):
    """Stream paired degradation by label: fixed channel mask and 10 dB band-limited noise."""
    from scipy.signal import butter, sosfiltfilt
    channels = np.random.default_rng(p['mask_seed']).permutation(raw.shape[2])
    keep = channels[p['zero'][mode]:]
    rng = np.random.default_rng(p['noise_seed'])
    band = butter(p['order'],p['band'],fs=p['fs'],btype='bandpass',output='sos')
    power = lambda v: np.mean(v**2,axis=(-2,-1),keepdims=True)
    for y in range(len(raw)):
        x = raw[y][:,keep,:]
        white = rng.standard_normal(x.shape,dtype=np.float32)
        filtered = sosfiltfilt(band,white,axis=-1).astype(np.float32)
        scale = np.sqrt(10**(-p['noise_db']/10)*power(x)/np.maximum(power(filtered),np.finfo(np.float32).tiny))
        noise = np.zeros(raw[y].shape,dtype=raw.dtype)
        noise[:,keep,:] = filtered*scale
        yield y,noise


def degrade(raw, mode, p):
    """Full-array degradation helper for small inputs and bitwise checks against degrade_labels."""
    channels = np.random.default_rng(p['mask_seed']).permutation(raw.shape[2])
    signal = np.array(raw)
    signal[:,:,channels[:p['zero'][mode]]] = 0
    noise = np.zeros(raw.shape,dtype=raw.dtype)
    for y,ny in degrade_labels(raw,mode,p):
        noise[y] = ny
    return signal,noise


def source_temperature(job):
    """Load held-out source temperature by model, subject, and weight hash; reuse T4 for k>=4."""
    path = Path(__file__).resolve().parents[1] / config()['source_val'] / f"{job['model']}-{job['sub']}.npz"
    with np.load(path,allow_pickle=False) as data:
        for key,file in [('weight_sha256',job['weights']),('split_sha256',config()['split'])]:
            if str(data[key]) != hashlib.sha256(Path(file).read_bytes()).hexdigest():
                raise ValueError(f'Source validation cache mismatch for {file}')
        t = float(data['T1' if job['k']==1 else 'T4'])
    if not np.isfinite(t) or t<=0:
        raise ValueError('Invalid source temperature')
    return np.array(t)


@torch.inference_mode()
def source_stats(job, model, device, v):
    """Compute cosine column priors and concept-mean bank on the 165 held-out validation concepts."""
    cfg = config()
    split = json.loads(Path(cfg['split']).read_text())
    ids = (np.array(split['source_val_images'])[:,None]*4 + np.arange(4)).ravel()
    file = Path(cfg['train'])/job['sub']/'preprocessed_eeg_training.npy'
    raw = waveform(file,(16540,4,63,250)).reshape(-1,63,250)
    parts = []
    for lo in range(0,len(ids),job['batch_size']):
        batch = torch.from_numpy(raw[ids[lo:lo+job['batch_size']]].astype('f')).to(device)
        h = model(batch,torch.zeros(len(batch),dtype=torch.long,device=device)) if job['model']=='ATM' else model(batch)
        parts.append(h.float().cpu())
    sims = normalize(torch.cat(parts)) @ v.T
    concepts = ids//40
    bank = torch.stack([sims[concepts==c].mean(0) for c in np.unique(concepts)])
    return dict(source_T=source_temperature(job),source_mean=sims.mean(0).numpy(),
                source_std=sims.std(0,correction=0).numpy(),source_bank=bank.numpy())


@torch.inference_mode()
def export(job, target):
    """Synthetic inputs are for environment smoke checks only; real exports require frozen weights."""
    name,device = job['model'],job['device']
    smoke = job.get('smoke',False)
    if not smoke and not job.get('weights'):
        raise ValueError('Frozen weights are required for non-smoke export')
    torch.manual_seed(42)
    model,image = build(name,device,job.get('weights'))
    if smoke:
        channels = 17 if name in ('NeuroBridge','UBP') else 63
        x = np.random.default_rng(42).normal(size=(8,channels,250)).astype('f')
        img,labels,sessions = torch.randn(8,1024),np.arange(8),np.repeat([1,2],4)
        chunks = [(x,labels,sessions)]
    elif 'input' in job:
        with np.load(job['input'],allow_pickle=False) as f:
            x,img = f['eeg'],torch.from_numpy(f['gallery']).float()
            labels,sessions = f['labels'],f['sessions']
        chunks = [(x,labels,sessions)]
    elif name in ('ATM','NICE','EEGConformer') and job['mode'] in ('Clean','Mild','R2'):
        img = torch.load('dataset/ViT-H-14_features_test.pt',map_location='cpu',weights_only=True)['img_features'].float()
        chunks = clean_chunks(job)
    else:
        raise ValueError('This model or mode requires matching preprocessed inputs')
    v = normalize(image(img.to(device))).cpu()
    parts,lab,sess = [],[],[]
    for x,ls,ss in chunks:
        for batch in torch.as_tensor(x,dtype=torch.float32).split(job['batch_size']):
            batch = batch.to(device)
            h = model(batch,torch.zeros(len(batch),dtype=torch.long,device=device)) if name=='ATM' else model(batch)
            parts.append(h.float().cpu())
        lab.append(ls)
        sess.append(ss)
    h = torch.cat(parts)
    labels,sessions = np.concatenate(lab),np.concatenate(sess)
    native = h @ v.T
    if name=='NeuroBridge':
        native = normalize(h) @ v.T
    elif name!='UBP':
        native *= float(model.logit_scale)
    meta = {k:job[k] for k in ('model','sub','mode','k','version')}
    if smoke:
        meta.update(mode='Synthetic',version='cpu-smoke',sub='synthetic')
    extra = source_stats(job,model,device,v) if job.get('source') and name in ('ATM','NICE','EEGConformer') else {}
    np.savez(target,meta=json.dumps(meta),h=h.numpy(),V=v.numpy(),native=native.numpy(),
             labels=labels,sessions=sessions,**extra)
    print(name,device,tuple(h.shape),tuple(v.shape),torch.__version__,flush=True)


if __name__=='__main__':
    export(json.loads(sys.argv[1]),sys.argv[2])
