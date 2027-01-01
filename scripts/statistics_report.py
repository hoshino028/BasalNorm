"""Participant-paired analyses from archived observations."""
import numpy as np
import pandas as pd
from reproduce import read, ROOT

out=ROOT/"generated"
out.mkdir(exist_ok=True)
def save(data,name):
    data.to_csv(out/(name+".csv"), index_label={"transfer_pairs":["dataset","k","method"], "concentration":["panel","m","method"], "components":["group","contrast"], "sensitivity":["group","variant"], "background_ci":["condition","metric"], "mean_regret_difference":["method"], "worst_regret_difference":["method"], "fresh":["method"], "scale_regret":["method"]}.get(name))

def paired(data,n=5000):
    a=np.asarray(data)
    ix=np.random.default_rng(42).integers(0,len(a),(n,len(a)))
    lo,hi=np.quantile(a[ix].mean(1),[.025,.975],axis=0)
    return pd.DataFrame(dict(estimate=a.mean(0),lo=lo,hi=hi),index=data.columns)

key="condition subject model k seed session".split()
main=read("main")
a=main.groupby(["condition","subject"])[list(main.columns[7:])].mean()
arr=a.to_numpy().reshape(16,10,8)
ix=np.random.default_rng(42).integers(0,10,(10000,10))
boot=np.stack([c[ix].mean(1) for c in arr],axis=1)
ref=read("main8_cells").pivot(index="cell",columns="method",values="aurc_lo")
np.testing.assert_allclose(np.quantile(boot,.025,axis=0),ref[a.columns],atol=1e-7,rtol=0)
regret=boot-boot.min(axis=2,keepdims=True)
for name,z in [("worst",regret.max(1)),("mean",regret.mean(1))]:
    save(pd.DataFrame(np.quantile(z-z[:,[0]],[.025,.975],axis=0).T,index=a.columns,columns=["lo","hi"]),name+"_regret_difference")
fresh=a.loc[["ATM8_Zipf","ATM16_Zipf","UBP16_Zipf"]].groupby(level=1).mean()
save(paired(fresh.sub(fresh.BasalNorm,axis=0),10000),"fresh")
f=read("ablation_raw").merge(main[key+["BasalNorm"]],on=key,validate="1:1")
assert len(f)==2840
b=f.groupby(["condition","subject"])[["Scale","Uncapped","Row","Common","BasalNorm"]].mean()
c=b.groupby(level=0).mean()
np.testing.assert_allclose(c,read("core_cells").pivot(index="cell",columns="method",values="aurc")[c.columns],atol=1e-7,rtol=0)
save(c,"ablations")
b["H"]=b.Scale-b.Uncapped
b["G"]=b.Uncapped-b.BasalNorm
b["H+G"]=b.Scale-b.BasalNorm
def groups(t):
    idx=t.index.get_level_values(0)
    return {"All":t,"Natural":t[idx.str.startswith("N_")],"Burst":t[idx.str.endswith("Replacement")],"Zipf":t[idx.str.contains("Zipf|^Z_")],"Fresh":t[idx.isin(["ATM8_Zipf","ATM16_Zipf","UBP16_Zipf"])],"No80":t[idx!="UBP80_Zipf"]}
save(pd.concat({k:paired(v.groupby(level=1).mean()[["H","G","H+G"]]) for k,v in groups(b).items()}),"components")
v=read("variants")
v["random"]=v.filter(regex="^random1").mean(axis=1)
cols="BasalNorm Uncapped hard random beta1 beta4 L64 L256 tau4 tau16 alpha1 alpha2".split()
z=v.groupby(["condition","subject"])[cols].mean()
save(pd.concat({k:paired(t.sub(t.BasalNorm,axis=0).groupby(level=1).mean()) for k,t in groups(z).items()}),"sensitivity")
t=read("task2_raw")
check=t.merge(main,on=key,validate="1:1")
assert len(check)==2840
np.testing.assert_allclose(check.BasalNorm_x,check.BasalNorm_y,rtol=0,atol=1e-7)
cols="NoHist Ungated Const-0.75 Const-0.50 Const-0.25 Hard BasalNorm".split()
save(t.groupby(["condition","subject"])[cols].mean().groupby(level=0).mean(),"constant_weight")
p=read("task1_raw")
assert p.reuse.eq(0).all()
save(pd.concat({k:paired(t[cols].sub(t.NoHist,axis=0).groupby(t.subject).mean()) for k,t in p.groupby(["panel","m"])}),"concentration")
x=read("transfer")
cols=list(x.columns[5:-1])
assert len(x)==840
save(pd.concat({k:paired(t[cols].sub(t.BasalNorm,axis=0).groupby(t.subject).mean()) for k,t in x.groupby(["dataset","k"])}),"transfer_pairs")
t=read("online")
assert len(t)==30800 and not t.duplicated("flow k model sub sid seed method target controller".split()).any()
q=t.groupby("flow k sub target method controller".split())[["n","K","errorsK","accepted","errors","errors_own"]].sum()
s=pd.DataFrame(dict(risk=100*q.errors/q.accepted,coverage=100*q.accepted/q.n,common=100*q.errorsK/q.K))
s["mae"]=(s.coverage-100*s.index.get_level_values("target")).abs()
save(s.groupby(level=["flow","k","target","method","controller"]).mean(),"online")
print("Checked participant bootstrap, ablations, controlled streams, transfer and online keys.")
d=read("background").copy()
assert not d.duplicated(key).any() and d.sum_removed.min()>0
d["correct_share"]=d.correct_removed/d.sum_removed
cols=["top1","correct_share"]
for tag in ["Uncapped","BasalNorm","CF"]:
    for pop in ["popular","winner"]:
        cols.append("any_"+pop+"_abs_"+tag)
    cols.append(tag+"_aurc")
diagnostic=d.groupby(["condition","subject"])[cols].mean()
save(diagnostic.groupby(level=0).mean(),"background")
save(pd.concat({k:paired(t) for k,t in diagnostic.groupby(level=0)}),"background_ci")
temp=read("temp14_cells").pivot(index="cell",columns="method",values="aurc")
reg=temp.sub(temp.min(axis=1),axis=0)
summary=pd.DataFrame({"mean":reg.mean(),"worst":reg.max()})
ref=read("temp14_bootstrap").query("scheme=='equal_conditions'").set_index("method")
np.testing.assert_allclose(summary,ref.loc[summary.index,["mean","worst"]],atol=1e-7,rtol=0)
save(summary,"scale_regret")
print("Background diagnostics and 14-method regret point estimates verified.")


# Temperature selection uses validation data only. Each decoder and subject has equal weight.
val=read("scale_validation")
assert len(val)==5850 and not val.duplicated(["model","sub","task","fold","seed","flow"]).any()
names=["NNN","Sinkhorn","DBSN"]
grid=[10,20,40,60,80,100,150,200,300,500]
v=val[val.flow!="Natural"].groupby(["task","flow","model","sub"]).mean(numeric_only=True).mean()
tuning=pd.DataFrame({m:[v[m+str(j)] for j in grid] for m in names},index=grid)
assert tuning.idxmin().tolist()==[60,40,60]
save(tuning,"temperature_selection")
scaled=main.merge(read("scale_streams"),on=key+["n"],validate="1:1")
assert len(scaled)==2840 and scaled.notna().all().all()
cols=list(scaled.columns[7:])
a=scaled.groupby(["condition","subject"])[cols].mean()
np.testing.assert_allclose(a.groupby(level=0).mean(),temp[cols],atol=1e-7,rtol=0)
arr=a.to_numpy().reshape(16,10,14)
ix=np.random.default_rng(42).integers(0,10,(10000,10))
boot=np.stack([c[ix].mean(1) for c in arr],axis=1)
reg=boot-boot.min(2,keepdims=True)
for field,z in [("mean",reg.mean(1)),("worst",reg.max(1))]:
    for label,values in [(field,z),("diff_"+field,z-z[:,[0]])]:
        for suffix,prob in [("_lo",.025),("_hi",.975)]:
            estimate=np.quantile(values,prob,axis=0)
            np.testing.assert_allclose(estimate,ref.loc[cols,label+suffix],rtol=0,atol=1e-7)
            summary.loc[cols,label+suffix]=estimate
save(summary,"scale_regret")
print("Verified validation choices, 224 scale cells and 112 bootstrap endpoints.")
# B.4: Average folds and seeds before averaging tasks.
cols=["Fixed","Readout","BasalNorm"]
dev=read("development")
assert len(dev)==5895
v=dev[dev.source=="EEG2-val"].groupby(["flow","task","model","subject"])[cols].mean().groupby(level=0).mean()
caption=dev[dev.source.isin(["coco","flickr"])].groupby(["source","flow"])[cols].mean()
ab=pd.DataFrame([v.loc[["Uniform","Zipf"]].mean(),v.loc["Natural"],caption.mean(),dev[dev.source=="noise"][cols].mean(),read("scale_test").groupby(["condition","subject"])[cols].mean().groupby(level=0).mean().mean()],index=["validation","natural","caption","weak","test"])
np.testing.assert_allclose(ab,[[80.691,80.700,80.700],[80.554,80.556,80.556],[33.901,30.770,30.594],[96.955]*3,[68.256,68.277,68.278]],rtol=0,atol=.0005)
save(ab,"adaptive_scale")
fixed=read("fixed").groupby(["flow","sub"])[["unique","NNN","Sinkhorn","DBSN","BasalNorm"]].mean()
save(fixed.groupby(level=0).mean(),"fixed_vectors")
save(pd.concat({k:paired(t[["NNN","Sinkhorn","DBSN"]].sub(t.BasalNorm,axis=0),10000) for k,t in fixed.groupby(level=0)}),"fixed_pairs")
q=read("online").groupby("controller target flow k sub method".split())[["n","K","accepted","errors","errorsK","errors_own"]].sum()
d=pd.DataFrame({"online":100*q.errors/q.accepted,"matched":100*q.errorsK/q.K})
d["count"]=100*q.errors_own/q.accepted-d.matched
d["selection"]=d.online-100*q.errors_own/q.accepted
gap=d.xs("NNN",level="method")-d.xs("BasalNorm",level="method")
np.testing.assert_allclose(gap.online,gap.matched+gap["count"]+gap.selection,atol=1e-9)
save(gap.groupby(level=["controller","target"]).mean(),"decomposition")
lat=read("latency")
assert len(lat)==32 and not lat.duplicated(["method","M"]).any()
save(lat.pivot(index="method",columns="M",values=["median_ms","p95_ms"]),"latency")
print("Scale ablations, fixed-vector controls and online decomposition checked.")

# B.5, C.4 and D.1: paired comparisons preserve the participant axis.
diag=read("background")
diag["winner_error"]=diag.any_winner_abs_CF-diag.any_winner_abs_BasalNorm
diag["restored_aurc"]=100*(diag.CF_aurc-diag.BasalNorm_aurc)
diag["popular_error"]=diag.any_popular_abs_CF-diag.any_popular_abs_BasalNorm
diag["past_winner_error"]=diag.pre_any_winner_abs_CF-diag.pre_any_winner_abs_BasalNorm
save(pd.concat({k:paired(t.groupby("subject")[["winner_error","restored_aurc","popular_error","past_winner_error"]].mean()) for k,t in diag.groupby("condition")},names=["condition","contrast"]),"restoration")
nat=main.merge(read("ablation_raw")[key+["Uncapped"]],on=key,validate="1:1")
nat=nat[nat.condition.isin(["N_Clean","N_intra","N_inter"])]
rows=[]
for (condition,k),t in nat.groupby(["condition","k"]):
    a=t.groupby("subject")[["BasalNorm","Uncapped","Sinkhorn"]].mean()
    for m,row in paired(a[["Uncapped","Sinkhorn"]].sub(a.BasalNorm,axis=0)).iterrows():
        rows.append([condition,k,a.BasalNorm.mean(),m,*row])
save(pd.DataFrame(rows,columns=["condition","k","BasalNorm","comparator","delta","lo","hi"]).set_index(["condition","k","comparator"]),"natural_pairs")
s=read("online").groupby("controller target flow k sub method".split())[["n","K","accepted","errors","errorsK"]].sum()
s["risk"]=100*s.errors/s.accepted
s["matched"]=100*s.errorsK/s.K
s["coverage"]=100*s.accepted/s.n
s["mae"]=(s.coverage-100*s.index.get_level_values("target")).abs()
s=s[["risk","matched","coverage","mae"]]
save(s.groupby(level=["controller","target","method"]).mean(),"online_summary")
details=[]
for method in ["NNN","MSP","Sinkhorn","Ungated"]:
    gap=s.xs(method,level="method")-s.xs("BasalNorm",level="method")
    for setting,t in gap.groupby(level=[0,1,2,3]):
        for metric,row in paired(t).iterrows():
            details.append([*setting,method,metric,*row])
save(pd.DataFrame(details,columns="controller target flow k comparator metric estimate lo hi".split()).set_index(["controller","target","flow","k","comparator","metric"]),"online_pairs")
print("Restoration, natural-stream and controller comparisons generated.")
