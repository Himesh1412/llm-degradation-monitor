"""Full system, one replay, alert by alert: what the monitor learned, what fired, why, and what it called it.

Runs every part together on the real-answer timeline (TinyLlama / GPT-2 answers):
context adjustment -> PCA first line -> autoencoder second look -> slow-decline check (CUSUM)
-> Shapley attribution -> cause rules + peer check, with faithfulness as the fifth signal.

    python alert_log.py
"""
import numpy as np

import evaluate_dataset as ed
import real_test as rt
from detector import Monitor
from make_data import GROUPS, N_NORMAL, T_TOTAL

NAMES = ["relevance", "length", "latency", "cost", "faithfulness"]
COLS = [0, 1, 2, 3, 5]
SEED = 0

_, arr = rt.load_traces(faith=True)
ds = rt.build_timeline(arr, SEED)
mon = Monitor(persist=3, peer=True, cusum=True, cusum_k=1.0, response_cols=COLS, method="either").fit(ds.data, None, n_train=N_NORMAL)

print("TRAINING (healthy days 0-%d only)" % (N_NORMAL - 1))
print(f"{'group':<10}{'PCA parts kept':<16}{'PCA alert line':<16}{'CUSUM charts'}")
for g, name in enumerate(GROUPS):
    charts = sum(1 for k in mon.cus_h if k[0] == g)
    print(f"{name:<10}{mon.models[g].k:<16}{mon.models[g].upper:<16.2f}{charts}")
print(f"autoencoder overfitting check (1.0 = none): {mon.ae.overfit_ratio:.2f}")

n = mon.scores(ds.data, None)                              # combined score: PCA or autoencoder
alerts = mon.alerts(n)
mon.set_method("pca");  pca = mon.scores(ds.data, None) / np.array([m.upper for m in mon.models])[:, None]
mon.set_method("ae");   ae = mon.scores(ds.data, None) / mon.ae.upper[:, None]
mon.set_method("either"); mon.scores(ds.data, None)
cus = {(t, g) for (t, g, j, s) in (mon._cus_events or [])}

episodes, cur = [], []
for a in sorted(alerts, key=lambda a: (a[0], a[1])):
    if cur and a[0] - cur[-1][0] > ed.EP_GAP:
        episodes.append(cur)
        cur = []
    cur.append(a)
if cur:
    episodes.append(cur)


def key_event(t):
    for e in ds.events:
        if e.start <= t <= e.end + ed.GRACE:
            return e
    return None


print("\nALERT LOG  (days %d-%d, one line per alert episode)" % (N_NORMAL, T_TOTAL - 1))
print(f"{'day':<12}{'groups':<24}{'fired by':<14}{'label read at':<14}{'cause named'}")
for ep in episodes:
    t0 = ep[0][0]
    groups = sorted({g for _, g in ep})
    t_lab = min(t0 + mon.label_lag, T_TOTAL - 1)
    labels, affected, info = mon.diagnose(ds.data, n, t_lab, None)
    by = []
    for t, g in ep[:len(groups) + 3]:
        if t == t0 or True:
            if pca[g, t] >= 1: by.append("PCA")
            if ae[g, t] >= 1: by.append("AE")
            if (t, g) in cus: by.append("CUSUM")
    by = "+".join(sorted(set(by))) or "-"
    gnames = ",".join(GROUPS[g] for g in groups)
    gnames = gnames if len(groups) < 4 else "all four"
    print(f"{ed.day(t0) + ' d' + str(t0):<12}{gnames:<24}{by:<14}{'d' + str(t_lab):<14}{'+'.join(sorted(labels))}")
    for g in groups[:2]:
        if g in info:
            phi = np.maximum(info[g]["phi"], 0)
            share = phi / phi.sum() if phi.sum() > 0 else phi
            top = sorted(zip(NAMES, share), key=lambda x: -x[1])[:3]
            print("            %-10s signals: %s" % (GROUPS[g], "  ".join(f"{s} {100 * v:.0f}%" for s, v in top)))
    e = key_event(t0)
    print("            answer key: " + (f"{e.id} {e.cause} ({e.kind}), days {e.start}-{e.end}" if e else "no event - FALSE ALARM"))

res = ed.run_dataset(SEED, False, fitted=(ds, mon, None))
print("\nSCOREBOARD vs the answer key")
ed.print_canonical(res)
