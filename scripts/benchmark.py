"""Single-thread timing from synthetic inputs. Compare protocols, not machine speeds."""
import os
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"
import sys,time,csv
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from basalnorm import BasalNorm
from basalnorm.baselines import logprob

def benchmark(m,n,method,rng):
    if m==20000 and method in ("DBSN","Sinkhorn"):
        n=10
    x=rng.normal(0.,.08,size=(128+n,m))
    pred=x.argmax(1)
    if method=="DBSN":
        bank=np.column_stack([x,rng.normal(0.,.08,(len(x),200))])
    else:
        bank=x
    model=BasalNorm()
    elapsed=[]
    history=np.empty((128,bank.shape[1]))
    for i,(row,j) in enumerate(zip(x,pred)):
        start=time.perf_counter_ns()
        h=history[:min(i,128)]
        if method=="BasalNorm":
            value=model.step(row,j)
        elif method=="MSP":
            value=logprob(row,j)
        elif method=="Margin":
            z=np.partition(row,-2)
            value=z[-1]-z[-2]
        elif method=="MaxLogit-p2":
            z=row-row.mean()
            value=z[j]/np.linalg.norm(z)
        elif method=="NNN":
            value=logprob((row-.75*h.sum(0)/max(1,len(h)))/.01,j)
            history[i%128]=row
        elif method=="QB-Norm":
            z=row*20
            if j in pred[max(0,i-128):i]:
                z=z-np.log(h.sum(0))
            value=logprob(z,j)
            history[i%128]=np.exp(row*20)
        else:
            z=row/.01
            if i:
                u=np.ones(h.shape[1])
                for _ in range(10):
                    u=1/(h.T@(1/(h@u)))
                z+=np.log(u[:m])
            value=logprob(z,j)
            history[i%128]=np.exp(bank[i]/.01)
        duration=time.perf_counter_ns()-start
        if not np.isfinite(value):
            raise ArithmeticError(method)
        if i>=128:
            elapsed.append(duration/1e6)
    return [method,m,n,np.median(elapsed),np.mean(elapsed),np.percentile(elapsed,95)]

if __name__=="__main__":
    if hasattr(os,"sched_setaffinity"):
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    rng=np.random.default_rng(42)
    writer=csv.writer(sys.stdout)
    writer.writerow(["method","M","n_timed","median_ms","mean_ms","p95_ms"])
    for m,n in [(200,300),(1000,150),(5000,60),(20000,25)]:
        for method in "BasalNorm Sinkhorn DBSN MSP Margin MaxLogit-p2 NNN QB-Norm".split():
            writer.writerow(benchmark(m,n,method,rng))
