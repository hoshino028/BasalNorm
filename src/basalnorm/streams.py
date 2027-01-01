import numpy as np
T_CFG = {'zipf_ks': [1, 4], 'zipf_head': 6, 'zipf_exp': 1.2}
Z = {"hot_fraction": 0.1}

def samples(y,seed,m):
    """Match reference RNG consumption, preserving arrival order for equal-length controls."""
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(y))
    classes,inv=np.unique(y,return_inverse=True)
    ranks=np.argsort(rng.permutation(len(classes)))+1
    rank=ranks[inv]
    ix=np.flatnonzero(rng.random(len(y))<np.minimum(1.,(T_CFG['zipf_head']/rank)**T_CFG['zipf_exp']))
    pop=np.zeros(m,bool)
    pop[classes]=ranks<=int(len(classes)*Z['hot_fraction'])
    return pop,ix,np.sort(order[:len(ix)])

P = {"phase":200, "burst":3}
C = {"phase":200, "replacement_seed":917}
def streams(y,i,k,seed):
    rng=np.random.default_rng([seed,i-1])
    n=P['phase']
    if k==80:
        rng.permutation(n)
        hot=rng.permutation(n)
        p=np.arange(1,n+1,dtype=float)**(-T_CFG['zipf_exp'])
        yield 'Zipf',hot[np.searchsorted((p/p.sum()).cumsum(),rng.random(n))]
    else:
        order=rng.permutation(len(y))
        yield 'Zipf',order[samples(y[order],seed,n)[1]]
    labels=np.r_[rng.permutation(n),np.repeat(rng.permutation(n),P['burst'])[:n],rng.permutation(n)]
    pool=[list(rng.permutation(np.flatnonzero(y==j))) for j in range(n)]
    yield 'Switch',np.array([pool[j][0] if k==80 else pool[j].pop() for j in labels])
def replacement(y,b,i,seed):
    rng=np.random.default_rng([C['replacement_seed'],seed,i])
    n=C['phase']
    mid=b[n:2*n]
    labels=rng.integers(0,n,2*n)
    pools=[list(rng.permutation(np.flatnonzero(y==j))) for j in range(n)]
    for idx in mid:
        if idx in pools[y[idx]]:pools[y[idx]].remove(idx)
    seq=[]
    for j in labels:
        if not pools[j]:pools[j]=list(rng.permutation(np.flatnonzero(y==j)))
        seq.append(pools[j].pop())
    return np.r_[seq[:n],mid,seq[n:]]

def transfer_streams(y,m,seed):
    rng=np.random.default_rng(seed)
    pools=[rng.permutation(np.flatnonzero(y==i)) for i in range(m)]
    assert all(map(len,pools))
    p=np.arange(1,m+1,dtype=float)**-1.2
    p=rng.permutation(p/p.sum())
    u=rng.integers(m,size=m)
    z=rng.choice(m,m,p=p)
    sw=u.copy()
    a,b=3*m//10,7*m//10
    sw[a:b]=rng.choice(m,b-a,p=p)
    for name,seq in zip(['Permutation','Uniform','Zipf','Switch'],[rng.permutation(m),u,z,sw]):
        counts=np.zeros(m,int)
        ids=[]
        for j in seq:
            ids.append(pools[j][counts[j]%len(pools[j])])
            counts[j]+=1
        yield name,np.array(ids)

SUBS = [f"sub-{i:02}" for i in range(1,11)]
K = {"active":50}
T_CFG["seeds"] = list(range(42,47))
def fixed_streams(sub,y):
    """Assign popularity and active classes randomly; reset state at query 0 for all methods."""
    n = len(y)
    assert np.array_equal(np.sort(y), np.arange(n))
    for seed in T_CFG['seeds']:
        rng = np.random.default_rng([seed,SUBS.index(sub)])
        order = rng.permutation(n)
        hot = rng.permutation(n)
        p = np.arange(1,n+1,dtype=float)**(-T_CFG['zipf_exp'])
        draws = rng.random(n)
        yield seed,'Permutation',order
        yield seed,'Replacement',hot[(draws*n).astype(int)]
        yield seed,'Zipf',hot[np.searchsorted((p/p.sum()).cumsum(),draws)]
        yield seed,'Active',hot[(draws*K['active']).astype(int)]

def concentration(y,subject,seed,k,active):
    """Nested distinct UBP-Intra observations at fixed stream length."""
    n={16:100,4:200}[k]
    if active not in ({100,50,25,20} if k==16 else {200,100,50,25,20,10}):
        raise ValueError("unknown target count")
    rng=np.random.default_rng([seed,subject-1,k])
    classes=rng.permutation(200)
    pools=[rng.permutation(np.flatnonzero(y==c)) for c in range(200)]
    ix=np.concatenate([pools[c][:n//active] for c in classes[:active]])
    if len(np.unique(ix))!=n:
        raise ValueError("insufficient distinct observations")
    return ix[np.random.default_rng([seed,subject-1,k,active]).permutation(n)]
