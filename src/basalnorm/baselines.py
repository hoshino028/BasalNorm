"""Reference baselines for one session. All confidence scores increase with certainty."""
import numpy as np

def logprob(row, winner):
    z=row-row.max()
    return z[winner]-np.log(np.exp(z).sum())

def transport(history, temperature):
    kernel = np.exp(history.T / temperature)
    u = np.ones(len(kernel))
    for _ in range(10):
        v = 1 / (kernel.T @ u)
        u = 1 / (kernel @ v)
    return np.log(u)

def compare(similarity, native, auxiliary, p):
    """Use 200 matched auxiliary similarities per query and a source-selected p."""
    s, x, aux = [np.asarray(a,dtype=float) for a in (similarity,native,auxiliary)]
    if s.shape != x.shape or aux.shape != (len(s),200) or s.ndim != 2:
        raise ValueError("incompatible session inputs")
    if p not in range(10) or not all(np.isfinite(a).all() for a in (s,x,aux)):
        raise ValueError("invalid input or norm")
    for i,row in enumerate(s):
        j = x[i].argmax()
        z = x[i]-x[i].mean()
        start = max(0,i-128)
        h = s[start:i]
        scale = np.linalg.norm(z,ord=p)
        if not scale:
            raise ValueError("constant native logits have undefined p-norm score")
        q = 20*row
        if len(h) and j in h.argmax(axis=1):
            q -= np.logaddexp.reduce(20*h,axis=0)
        nnn = row - .75*h.mean(axis=0) if len(h) else row
        sink = row/.01
        dbsn = sink.copy()
        if len(h):
            sink += transport(h,.01)
            dbsn += transport(np.column_stack([h,aux[start:i]]),.01)[:len(row)]
        yield {"MSP":logprob(x[i],j), "Margin":z.max()-np.partition(z,-2)[-2],
               "MaxLogit-pNorm":z.max()/scale, "QB-Norm":logprob(q,j),
               "NNN":logprob(nnn/.01,j), "Sinkhorn":logprob(sink,j),
               "DBSN":logprob(dbsn,j)}
