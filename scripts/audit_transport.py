"""Compare the recorded and supplement protocols on the ATM reference stream."""
import argparse
import sys
from pathlib import Path
import numpy as np
from reproduce import read

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from basalnorm import BasalNorm
from basalnorm.baselines import compare, logprob, transport
from basalnorm.metrics import aurc

def normalized(a):
    a=a.astype(float)
    return a/np.linalg.norm(a,axis=1,keepdims=True)

def run(cache,bank,validation):
    with np.load(cache,allow_pickle=False) as d:
        s=normalized(d["h"])@d["V"].astype(float).T
        x=d.get("native",s).astype(float)
        w=x.argmax(1)
        hits=w==d["labels"]
        assert len(s)==200 and len(np.unique(d["sessions"]))==1
        aux=normalized(d["h"])@normalized(np.load(bank,allow_pickle=False)[:200]).T
    with np.load(validation,allow_pickle=False) as d:
        q=d["logits4"].astype(float)
        z=q-q.mean(1,keepdims=True)
        ok=q.argmax(1)==d["labels4"]
        p=min(range(10),key=lambda j:aurc(ok,z.max(1)/np.linalg.norm(z,ord=j,axis=1)))
    rows=list(compare(s,x,aux,p))
    model=BasalNorm()
    scores={m:np.array([r[m] for r in rows]) for m in rows[0]}
    scores["BasalNorm"]=np.array([model.step(r,j) for r,j in zip(s,w)])
    ref=read("main").query("condition=='N_Clean' and subject==1 and model=='ATM' and k==80").iloc[0]
    for m,z in scores.items():
        value=100*aurc(hits,z)
        np.testing.assert_allclose(value,ref[m],atol=1e-7,rtol=0)
        print(m,"archive",value)
    from basalnorm.controls import component_scores,temperature_scores
    for file,records in [("scale_streams",list(temperature_scores(s,x,aux))),
                         ("ablation_raw",list(component_scores(s,x))),
                         ("scale_test",list(component_scores(s,x)))]:
        expected=read(file).query("condition=='N_Clean' and subject==1 and model=='ATM' and k==80").iloc[0]
        for name in records[0]:
            if name not in expected: continue
            value=100*aurc(hits,np.array([r[name] for r in records]))
            np.testing.assert_allclose(value,expected[name],atol=1e-7,rtol=0)
            print(file,name,value)
    for m,bank in [("Sinkhorn",s),("DBSN",np.column_stack([s,aux]))]:
        z=[logprob(r/.01+(transport(bank[max(0,i-128):i+1],.01)[:200] if i else 0),w[i]) for i,r in enumerate(s)]
        print(m,"including current",100*aurc(hits,np.array(z)))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cache",help="ATM-sub-01-Clean-80.npz")
    parser.add_argument("bank",help="First 200 ViT-H-14 training image embeddings in NPY format")
    parser.add_argument("validation",help="ATM-sub-01.npz source validation cache")
    args=parser.parse_args()
    run(args.cache,args.bank,args.validation)
