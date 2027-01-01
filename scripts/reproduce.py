"""Rebuild Table 1 from streams and archived baseline participant means."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
def read(name):
    return pd.read_csv(ROOT / "results" / (name + ".csv"))

def main():
    keys = "condition subject model k seed session".split()
    v = read("variants")
    r = read("replay_keys")
    f = v.merge(r, on=keys, validate="1:1", suffixes=("", "_ref"))
    assert len(f) == len(r) == len(v) == 2840
    for col in ["BasalNorm", "Uncapped", "n"]:
        np.testing.assert_allclose(f[col], f[col+"_ref"], atol=1e-7, rtol=0)
    a = f.groupby(["condition","subject"]).BasalNorm.mean().unstack()
    assert a.shape == (16,10) and a.notna().all().all()
    b = read("baseline_subjects").set_index(["method","sub"])
    assert b.shape == (70,16) and b.index.is_unique and b.notna().all().all()
    main = read("main")
    assert len(main)==2840 and not main.duplicated(keys).any() and main.notna().all().all()
    methods = list(main.columns[7:])
    subjects = main.groupby(["condition","subject"])[methods].mean()
    for m in methods[1:]:
        np.testing.assert_allclose(subjects[m].unstack(0)[b.columns],b.loc[m].sort_index(),atol=1e-7,rtol=0)
    cells = subjects.groupby(level=0).mean()
    np.testing.assert_allclose(cells.BasalNorm,a.mean(axis=1),atol=1e-7,rtol=0)
    ref = read("main8_cells").pivot(index="cell",columns="method",values="aurc")
    diff = (cells-ref).abs()
    print("Max absolute cell discrepancies", diff.max().to_dict())
    regret = cells.sub(cells.min(axis=1),axis=0)
    group = ["Natural" if c.startswith("N_") else "Burst" if c.endswith("Replacement") else "Zipf" for c in cells.index]
    table = cells.groupby(group).mean().T
    table["Zipf-Fresh"] = cells.loc[["ATM8_Zipf","ATM16_Zipf","UBP16_Zipf"]].mean()
    table["Zipf-UBP80"] = cells.loc["UBP80_Zipf"]
    table["Overall"] = cells.mean()
    table["MeanRegret"] = regret.mean()
    table["WorstRegret"] = regret.max()
    print(table.round(3).to_string())
    np.testing.assert_allclose(cells.loc[ref.index,ref.columns],ref,rtol=0,atol=1e-6)
    np.testing.assert_allclose(table.loc["BasalNorm",["Overall","MeanRegret","WorstRegret"]],[68.278,.216,1.099],rtol=0,atol=.0005)
    out = ROOT / "generated"
    out.mkdir(exist_ok=True)
    table.to_csv(out/"table1.csv")
    cells.to_csv(out/"conditions.csv")

if __name__ == "__main__":
    main()
