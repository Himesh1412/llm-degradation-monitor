"""Quality-only test with latency excluded (latency of the hot-temperature runs was timed while the CPU was shared)."""
import pandas as pd
import real_test as rt
import evaluate_dataset as ed
from detector import Monitor
from make_data import N_NORMAL
import sys
cusum = "--cusum" in sys.argv
_, arr = rt.load_traces(faith=True)
variants = {"no latency, 3 signals (rel, len, cost)": [0, 1, 3], "no latency + faithfulness": [0, 1, 3, 5]}
out = {k: [] for k in variants}
for seed in range(10):
    ds = rt.build_timeline(arr, seed, "quality")
    for n, cols in variants.items():
        mon = Monitor(persist=3, peer=True, cusum=cusum, cusum_k=1.0, response_cols=cols).fit(ds.data, None, n_train=N_NORMAL)
        out[n].append(ed.run_dataset(seed, False, fitted=(ds, mon, None)))
rows = []
for n, res in out.items():
    f, _, fa, qd = ed.aggregate(res); f = f.set_index("id")
    r = {"signals": n}
    for i in f.index:
        r[f"{i} caught%"], r[f"{i} cause%"], r[f"{i} days"] = f.loc[i, "detect"], f.loc[i, "cause_correct"], f.loc[i, "delay"]
    r["false/100d"] = round(100 * fa / qd, 2); rows.append(r)
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
