"""Score a single NPZ session with supplied native predictions."""
import argparse,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from basalnorm import BasalNorm
from basalnorm.baselines import compare
from basalnorm.metrics import aurc

def evaluate(path):
    with np.load(path,allow_pickle=False) as d:
        s,x,y=d["similarity"],d["native"],d["labels"]
        if s.shape!=x.shape or y.shape!=(len(s),) or not len(s) or not np.isfinite(x).all():
            raise ValueError("invalid session")
        if y.dtype.kind not in "iu" or np.any((y<0)|(y>=s.shape[1])):
            raise ValueError("expected zero-based gallery indices")
        w=x.argmax(axis=1)
        model=BasalNorm()
        scores={"BasalNorm":np.array([model.step(row,j) for row,j in zip(s,w)])}
        if "auxiliary" in d:
            rows=list(compare(s,x,d["auxiliary"],d["p"].item()))
            scores.update({m:np.array([r[m] for r in rows]) for m in rows[0]})
    return w==y,scores

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("sessions",nargs="+")
    data=[evaluate(p) for p in parser.parse_args().sessions]
    hits=np.concatenate([h for h,_ in data])
    for m in data[0][1]:
        print(m,100*aurc(hits,np.concatenate([d[m] for _,d in data])))
