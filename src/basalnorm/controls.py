"""Single-session reference implementations for component and scale controls."""
import numpy as np
from .baselines import logprob, transport

def component_scores(similarity, native, *, alpha=1.5, beta=2., window=128, tau=8.,
                     constant=None, random_seed=None, labels=None):
    """Return the frozen winner's confidence. Labels only affect diagnostic columns."""
    history=[]
    scale_sum=peak_sum=0.
    m=similarity.shape[1]
    rng=np.random.default_rng(random_seed)
    for i,(s,x) in enumerate(zip(similarity,native,strict=True)):
        j=int(x.argmax())
        z=s.astype(float)-s.mean(dtype=float)
        sd=z.std()
        r=alpha*z/max(scale_sum/i if i else sd,1e-8)
        gamma=min(4.,1+2*max(0.,peak_sum/i-np.sqrt(2*np.log(m)))) if i else 1.
        gap=np.diff(np.partition(r,-2)[-2:])[0]
        weight=np.exp(-beta*gamma*gap) if constant is None else constant
        if random_seed is not None:
            col=int(rng.integers(m,dtype=np.int32))
        else:
            col=j
        p=np.exp(r-np.logaddexp.reduce(r))
        weights=np.ones(m)
        weights[col]=weight
        a=gamma*r
        out={"Scale":logprob(a,j)}
        for method in ["BasalNorm","Uncapped","Row","Common","Fixed","Readout"] + (["CF","Oracle"] if labels is not None else []):
            numerator=np.full(m,tau/m)
            denominator=np.full(m,tau)
            for old_p,old_w,old_j,old_y,old_fixed in history:
                w=old_w
                if method=="Uncapped" or (method=="CF" and old_j!=old_y):
                    w=1.
                elif method=="Row":
                    w=old_w.min()
                elif method=="Oracle":
                    w=np.arange(m)!=old_y
                elif method in ("Fixed","Readout"):
                    w=old_fixed
                numerator+=w*old_p
                denominator+=1. if method=="Common" else w
            out[method]=logprob((r if method=="Fixed" else a)-np.log(numerator/denominator),j)
        yield out
        fixed=np.ones(m)
        fixed[j]=np.exp(-beta*gap)
        history.append((p,weights,j,None if labels is None else labels[i],fixed))
        if len(history)>window:
            history.pop(0)
        scale_sum+=sd
        peak_sum+=z.max()/max(sd,1e-8)

def temperature_scores(similarity,native,auxiliary):
    """Change the final scale while holding the historical corrections fixed."""
    s=np.asarray(similarity,dtype=float)
    aux=np.column_stack([s,auxiliary])
    total=0.
    for i,row in enumerate(s):
        start=max(0,i-128)
        hist=s[start:i]
        sd=row.std()
        a=1.5/max(total/i if i else sd,1e-8)
        total+=sd
        j=native[i].argmax()
        out={}
        for name,factor in [("NNN",60),("Sinkhorn",40),("DBSN",60)]:
            z=row/.01
            if i:
                if name=="NNN":
                    z=(row-.75*hist.mean(0))/.01
                else:
                    z+=transport(hist if name=="Sinkhorn" else aux[start:i],.01)[:len(row)]
            out[name+"_"+str(factor)]=logprob(z*(factor*.01),j)
            out[name+"_Nscale"]=logprob(z*(a*.01),j)
        yield out
