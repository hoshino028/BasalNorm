"""Purpose: Form session-balanced repeat groups and average EEG waveforms before decoding.
Key parameters: high_snr.json specifies grouping seed and k; original repeat indices are saved.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench.worker import build, waveform, config
from pathlib import Path
import torch, numpy as np, csv, json, sys
from torch.nn.functional import normalize
D=Path('dataset/high_snr')
D.mkdir(parents=True,exist_ok=True)
C=json.loads((Path(__file__).with_name('high_snr.json')).read_text())
name=sys.argv[1]
atm=name=='ATM'
@torch.inference_mode()
def run(i):
    sub=f'sub-{i:02}'
    dev=torch.device('cuda',(i-1)%torch.cuda.device_count())
    folder,key=('track1','ATM') if atm else ('ubp','UBP_intra')
    ref=np.load(f'dataset/test200_{folder}/{key}-{sub}-Clean-80.npz')
    v=torch.tensor(ref['V'],device=dev)
    sid=np.zeros((200,80),int)
    for row in csv.DictReader(open(f'dataset/trial_order/{sub}.csv')):
        sid[int(row['label_index']),int(row['cache_repeat_index'])]=int(row['session'])
    assert all(((sid==j).sum(1)==20).all() for j in range(1,5))
    if atm:
        raw=waveform(Path(f'dataset/Preprocessed_data_250Hz/{sub}/preprocessed_eeg_test.npy'),(200,80,63,250))
        x=torch.tensor(raw,dtype=torch.float32,device=dev)
        weights=f'bench/weights/ATM/{sub}.pt'
    else:
        data=torch.load(f'dataset/whiten_250Hz/{sub}/test.pt',map_location='cpu',weights_only=False)
        ix=[list(data['ch_names']).index(c) for c in config()['channels17']]
        mp=np.load(Path('dataset/test200_ubp').resolve().parent/f'{sub}-mapping.npz')['mapping']
        assert (np.sort(mp)==np.arange(80)).all()
        assert (np.asarray(data['session'])[np.arange(200)[:,None],mp]+1==sid).all()
        x=torch.as_tensor(data['eeg'][:,:,ix,:],device=dev,dtype=torch.float32)[np.arange(200)[:,None],mp]
        weights=f'bench/UBP/weights/eeg_intra-subject_ubp_EEGProjectLayer_RN50/{sub}_seed0/checkpoints/last.ckpt'
    net=build(name,dev,weights)[0]
    def decode(a):
        h=torch.cat([net(b,torch.zeros(len(b),device=dev,dtype=torch.long)) if atm else net(b) for b in a.split(C['batch'])])
        native=(h@v.T)*float(net.logit_scale) if atm else normalize(h)@v.T
        return h.cpu().numpy(),native.cpu().numpy()
    h,z=decode(x.mean(1))
    err=np.abs(z[ref['labels']]-ref['native']).max()
    print(name,i,err)
    assert err<.001 and (z[ref['labels']].argmax(1)==ref['native'].argmax(1)).all()
    rng=np.random.default_rng([C['group_seed'],i])
    order=np.argsort(sid+rng.random(sid.shape),axis=1).reshape(200,4,20).transpose(0,2,1)
    for k in C[name]:
        if k==80:continue
        ids=order.reshape(200,-1,k)
        assert (np.sort(ids.reshape(200,80))==np.arange(80)).all()
        a=x[np.arange(200)[:,None,None],ids].mean(2).flatten(0,1)
        h,z=decode(a)
        np.savez(D/f'{name}-{i}-{k}.npz',ids=ids,h=h,native=z,V=ref['V'],labels=np.repeat(np.arange(200),80//k))
for i in range(1,11):run(i)
