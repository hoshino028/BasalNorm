"""Fixed, adaptive readout, and BasalNorm scores for a single session."""
import torch
import numpy as np
def score(x,w,device="cuda"):
 conf=[(0,0,1,1,2,0,0),(2,2,1,1,2,0,0),(2,2,1,1,2,1,0)]
 T=lambda a:torch.as_tensor(a,device=device,dtype=torch.double)
 x=T(x);w=torch.as_tensor(w,device=device,dtype=torch.long)
 n,m=x.shape
 i=torch.arange(n,device=device)
 def prior(a):return torch.cat([a[:1],a.cumsum(0)[:-1]/i[1:]])
 def hist(a):
  b=torch.cat([torch.zeros_like(a[:1]),a.cumsum(0)])
  return b[:-1]-b[(i-128).clamp_min(0)]
 z=x-x.mean(1,keepdims=True);sd=z.square().mean(1).sqrt()
 r=z*(1.5/prior(sd).clamp_min(1e-8))[:,None]
 top=r.topk(2,1).values
 p=r.softmax(1);u=z/sd.clamp_min(1e-8)[:,None]
 ex={0:torch.zeros_like(sd),2:prior(u.max(1).values)-np.sqrt(2*np.log(m)),3:prior(u.pow(4).mean(1))-3}
 vals=[]
 for rule,c,form,q,beta,link,_ in conf:
  gamma=(1+c*ex[rule]).clamp(1,4);gamma[0]=1
  g=(-beta*(gamma if link else 1)*(top[:,0]-top[:,1])).exp() if beta>=0 else torch.zeros_like(sd)
  weight=torch.ones_like(r);weight[i,w]=g
  den=hist(weight)+8
  a=(hist(weight*(p.pow(q) if q else r.log_softmax(1)))+8*(m**(-q) if q else -np.log(m)))/den
  b=a.log()/q if q else a
  y=gamma[:,None]*r-b*(1 if form else gamma[:,None])
  vals.append(torch.stack([y.log_softmax(1)[i,w],gamma,g],1))
 return torch.stack(vals,1).cpu().numpy()
