"""Recreate the eight-method table from local feature banks, one stream at a time."""
import argparse
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate import compare, BasalNorm, aurc
from reproduce import read, ROOT
from basalnorm.streams import streams, replacement, samples

@lru_cache(maxsize=2)
def load(path):
    with np.load(path,allow_pickle=False) as d:
        h=d["h"].astype(float)
        h/=np.linalg.norm(h,axis=1,keepdims=True)
        s=h@d["V"].astype(float).T
        return h,s,d.get("native",s).astype(float),d["labels"],d.get("sessions",np.zeros(len(s)))

@lru_cache(maxsize=4)
def bank(path):
    a=np.load(path,allow_pickle=False)[:200].astype(float)
    if len(a)!=200:
        raise ValueError("Expected 200 auxiliary training features")
    return (a/np.linalg.norm(a,axis=1,keepdims=True)).T

@lru_cache(maxsize=32)
def exponent(path,k):
    with np.load(path,allow_pickle=False) as d:
        x=d[f"logits{k}"].astype(float)
        ok=x.argmax(1)==d[f"labels{k}"]
        z=x-x.mean(1,keepdims=True)
        return min(range(10),key=lambda p:aurc(ok,z.max(1)/np.linalg.norm(z,ord=p,axis=1)))

def score(data,row):
    c,sub,m,k,seed,j=row.condition,row.subject,row.model,row.k,row.seed,row.session
    ubp=m.startswith("UBP")
    model="UBP_intra" if m=="UBP" else m
    high=not c.startswith(("N_","Z_"))
    mode=c[2:] if c in ("N_Mild","N_R2") else "Clean"
    folder="test200_ubp" if ubp else "test200_track1"
    path=data/folder/f"{model}-sub-{sub:02}-{mode}-{k}.npz"
    if high and k!=80:
        path=data/"high_snr"/f"{m}-{sub}-{k}.npz"
    h,s,x,y,sid=load(path)
    p=2 if ubp else exponent(data/"source_val"/f"{m}-sub-{sub:02}.npz",1 if k==1 else 4)
    aux=bank(data/"banks"/((model if ubp else "core")+".npy"))
    blocks=np.split(np.arange(len(s)),np.flatnonzero(np.diff(sid))+1)
    if high:
        (_,z),(_,b)=streams(y,sub,k,seed)
        blocks=[z if c.endswith("_Zipf") else replacement(y,b,sub,seed)]
    elif c.startswith("Z_"):
        ix=blocks[j]
        blocks=[ix[samples(y[ix],seed+j,200)[1]]]
    hits=[]
    scores=[]
    for ix in blocks:
        decoder=BasalNorm()
        winners=x[ix].argmax(1)
        hits.extend(winners==y[ix])
        for i,w,b in zip(ix,winners,compare(s[ix],x[ix],h[ix]@aux,p),strict=True):
            b["BasalNorm"]=decoder.step(s[i],w)
            scores.append(b)
    if len(scores)!=row.n:
        raise ValueError(f"Stream length differs for {path}")
    return {m:100*aurc(np.asarray(hits),col.to_numpy()) for m,col in pd.DataFrame(scores).items()}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("--condition")
    parser.add_argument("--model")
    parser.add_argument("--subject",type=int)
    parser.add_argument("--k",type=int)
    parser.add_argument("--out",type=Path,default=ROOT/"generated"/"replayed.csv")
    args=parser.parse_args()
    table=read("main")
    for col in ["condition","model","subject","k"]:
        value=getattr(args,col)
        if value is not None:
            table=table.loc[table[col]==value]
    if table.empty:
        parser.error("No matching rows")
    args.out.parent.mkdir(exist_ok=True,parents=True)
    if args.out.exists():
        parser.error("Choose a new output path")
    for index,(_,row) in enumerate(table.iterrows()):
        y=score(args.data,row)
        np.testing.assert_allclose([y[m] for m in y],[row[m] for m in y],rtol=0,atol=1e-7)
        pd.DataFrame([{**row.iloc[:7].to_dict(),**y}]).to_csv(args.out,mode="a",header=index==0,index=False)
    print(f"Verified {len(table)} matched streams")
