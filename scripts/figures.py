"""Regenerate the quantitative figures from the archived runs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reproduce import ROOT, read
out=ROOT/"generated"
out.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
a=read("variants")
x=(a.Uncapped-a.BasalNorm).groupby([a.condition,a.subject]).mean().unstack()
ix=np.random.default_rng(42).integers(0,10,(5000,10))
x=x.loc[x.mean(axis=1).sort_values().index]
q=np.quantile(x.to_numpy()[:,ix].mean(axis=2),[.025,.975],axis=1)
fig,ax=plt.subplots(figsize=(7,5),layout="constrained")
ax.axvline(0,c="#7e8692",lw=.8)
for i,(k,v) in enumerate(x.iterrows()):
    color="#006e72" if v.mean()>0 else "#a8442e"
    ax.plot(q[:,i],[i,i],color=color,lw=1.4)
    ax.scatter(v.mean(),i,color=color,s=20)
ax.set_yticks(range(len(x)),x.index)
ax.set_xlabel("Ungated − BasalNorm (AURC points, paired 95% CI)")
fig.savefig(out/"winner_discount.pdf")
fig,axes=plt.subplots(1,3,figsize=(10,3.4),layout="constrained")
p=read("task1_raw")
for ax,(label,f) in zip(axes[:2],p.groupby("panel")):
    for m,c in [("Ungated","#a8442e"),("BasalNorm","#006e72")]:
        v=(f[m]-f.NoHist).groupby([f.m,f.subject]).mean().unstack()
        lo,hi=np.quantile(v.to_numpy()[:,ix].mean(axis=2),[.025,.975],axis=1)
        ax.plot(v.index,v.mean(axis=1),".-",label=m,color=c)
        ax.fill_between(v.index,lo,hi,color=c,alpha=.15)
    ax.axhline(0,color="gray",lw=.6)
    ax.set(title=label.replace("_"," "),xlabel="Presentations per target")
axes[0].set_ylabel("AURC relative to no history (points)")
axes[0].legend(frameon=False)
t=read("task2_raw")
cols=["Hard","Const-0.25","Const-0.50","Const-0.75","Ungated","BasalNorm"]
s=t[cols].sub(t.NoHist,axis=0).groupby([t.condition,t.subject]).mean().groupby(level=0).mean()
zipf=s.index.str.contains("^Z_|Zipf")
assert zipf.sum()==7
x=s.loc[~zipf].mean()
y=s.loc[zipf].mean()
ax=axes[2]
ax.plot(x.iloc[:-1],y.iloc[:-1],"o-",ms=4,color="#66768c",label="Constant weight")
for i,label in enumerate(["0",".25",".50",".75","1"]):
    ax.annotate(label,(x.iloc[i],y.iloc[i]),xytext=(4,3),textcoords="offset points")
ax.scatter(x.iloc[-1],y.iloc[-1],marker="*",s=90,color="#006e72",label="BasalNorm")
ax.margins(.15)
ax.set(title="Relative to no history",xlabel="Natural and Burst (9)",ylabel="Zipf (7)")
ax.legend(frameon=False)
fig.savefig(out/"concentration.pdf")

