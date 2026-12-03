"""Table 2 of the paper: minority classes and their train/test sizes after the temporal split.

python scripts/class_counts.py   (needs data/cicids2018 and data/cicids2017)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from augrobust.constraints import attackable
from augrobust.data import load_flows, time_split

for path in ("data/cicids2018", "data/cicids2017"):
    df = load_flows(path)
    n0 = len(df); df = df[attackable(df)]
    tr, te = time_split(df, test_frac=0.3)
    c, ct = tr["label"].value_counts(), te["label"].value_counts()
    print(f"{path}: {n0} flows, {n0 - len(df)} excluded (zero forward packets), train {len(tr)}, test {len(te)}")
    for k in c.index:
        if k != "BENIGN" and c[k] < 2000:
            print(f"  {k}: train {c[k]}, test {ct.get(k, 0)}")
