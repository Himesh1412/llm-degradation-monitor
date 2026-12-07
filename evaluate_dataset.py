"""Event-level evaluation of the PCA monitor on the realistic dataset (data/).

    python evaluate_dataset.py                    # canonical dataset, event by event, then all 10 variants
    python evaluate_dataset.py --variants 0       # canonical dataset only
    python evaluate_dataset.py --no-context       # ablation: PCA without weekday / load adjustment
    python evaluate_dataset.py --plot             # outputs/dataset_timeline.png

What counts as what
  failure event   the monitor should alert inside the event (or up to 5 days after it ends) in an affected
                  group, and name the right cause.
  benign event    looks alarming but is not a fault. Best outcome: stay quiet. Acceptable: alert but explain it
                  as an input (question) shift. Wrong: raise a fault label = FALSE ALARM.
  quiet period    everything else after training. Any alert there is a FALSE ALARM.
"""
import argparse
import os
from datetime import timedelta
import numpy as np
import pandas as pd

from make_data import GROUPS, N_NORMAL, T_TOTAL, N_VARIANTS, N_HOLDOUT, START, load_dataset, build, save, _paths
from detector import Monitor

GRACE = 5        # days after a failure ends during which an alert still belongs to it
EP_GAP = 7       # alerts closer together than this form one alert episode
G = len(GROUPS)


def day(t):
    return (START + timedelta(days=int(t))).strftime("%b %d")


def _relevant_groups(e):
    return set(e.groups) if e.cause == "retrieval" else set(range(G))


def _label(mon, ds, n, ctx, t, only_groups=None):
    t = int(min(max(t, mon.window), T_TOTAL - 1))
    labels, _, _ = mon.diagnose(ds.data, n, t, ctx, only_groups=only_groups)
    return labels or {"unexplained"}


def run_dataset(variant, use_ctx=True, fitted=None, **kw):
    """fitted = (dataset, already-fitted monitor, context) lets several methods share one (slow) autoencoder fit."""
    if fitted is None:
        ds = load_dataset(variant)
        ctx = ds.ctx if use_ctx else None
        mon = Monitor(**kw).fit(ds.data, ctx, n_train=N_NORMAL)
    else:
        ds, mon, ctx = fitted
    n = mon.scores(ds.data, ctx)
    alerts = mon.alerts(n)
    fails = [e for e in ds.events if e.kind == "failure"]
    benign = [e for e in ds.events if e.kind == "benign" and not e.in_train]

    attributed = set()
    fail_rows = []
    for e in fails:
        rg = _relevant_groups(e)
        in_window = [a for a in alerts if e.start <= a[0] <= e.end + GRACE and a[1] in rg]
        attributed.update(in_window)
        during = [a for a in in_window if a[0] <= e.end]
        row = dict(id=e.id, cause=e.cause, groups=",".join(GROUPS[g] for g in e.groups) or "all",
                   start=e.start, end=e.end, detected=bool(during), first=None, delay=np.nan,
                   named="-", result="MISSED", tail=0, wrong_group=0)
        if during:
            t0 = during[0][0]
            labels = _label(mon, ds, n, ctx, min(t0 + mon.label_lag, e.end))
            named = labels - {"unexplained"}
            row.update(first=t0, delay=t0 - e.start, named="+".join(sorted(named)) or "unexplained")
            row["result"] = "DETECTED, cause CORRECT" if named == e.truth else (
                "DETECTED, cause UNEXPLAINED" if not named else "DETECTED, cause WRONG/PARTIAL")
            row["exact"] = named == e.truth
        else:
            row["exact"] = False
        later = [a[0] for a in alerts if e.end < a[0] <= e.end + 20 and a[1] in rg]
        row["tail"] = (max(later) - e.end) if later else 0
        if e.cause == "retrieval":
            row["wrong_group"] = len({a[1] for a in alerts if e.start <= a[0] <= e.end + GRACE and a[1] not in rg})
        fail_rows.append(row)

    stray = [a for a in alerts if a not in attributed]            # alerts no failure accounts for
    episodes, cur = [], []
    for a in sorted(stray):
        if cur and a[0] - cur[-1][0] > EP_GAP:
            episodes.append(cur)
            cur = []
        cur.append(a)
    if cur:
        episodes.append(cur)

    def owner(t, g):
        for e in benign:
            if e.start - 1 <= t <= e.end + 2 and (not e.groups or g in e.groups):
                return e.id
        for e in fails:
            if e.start <= t <= e.end + GRACE:
                return "wrong-group@" + e.id
        return "-"

    ep_rows = []
    for ep in episodes:
        t0, g0 = ep[0]
        labels = _label(mon, ds, n, ctx, t0 + mon.label_lag, only_groups={g for _, g in ep})   # judged on its own groups
        explained = labels == {"input"}
        ep_rows.append(dict(t=t0, groups=",".join(sorted({GROUPS[g] for _, g in ep})), owner=owner(t0, g0),
                            labels="+".join(sorted(labels)), explained=explained))

    ben_rows = []
    for e in benign:
        mine = [r for r in ep_rows if r["owner"] == e.id]
        if not mine:
            status = "quiet"
        elif all(r["explained"] for r in mine):
            status = "explained as input"
        else:
            status = "FALSE ALARM (" + "; ".join(r["labels"] for r in mine if not r["explained"]) + ")"
        ben_rows.append(dict(id=e.id, cause=e.cause, groups=",".join(GROUPS[g] for g in e.groups) or "all",
                             start=e.start, end=e.end, status=status))

    covered = np.zeros(T_TOTAL, bool)
    for e in fails:
        covered[e.start:e.end + GRACE + 1] = True
    quiet_days = int((~covered[N_NORMAL:]).sum())
    fa = [r for r in ep_rows if not r["explained"]]
    return dict(ds=ds, mon=mon, n=n, alerts=alerts, fails=fail_rows, benign=ben_rows, episodes=ep_rows,
                false_alarms=len(fa), quiet_days=quiet_days, escalation=mon.escalation_rate(n, N_NORMAL, T_TOTAL))


def print_canonical(res):
    ds = res["ds"]
    print("=" * 100)
    print("CANONICAL DATASET  (training = days 0-%d, evaluation = days %d-%d)" % (N_NORMAL - 1, N_NORMAL, T_TOTAL - 1))
    print("=" * 100)
    print("\nFAILURES - the monitor should alert and name the cause\n")
    print(f"{'id':<4}{'true cause':<17}{'groups':<10}{'days':<10}{'first alert':<16}{'result':<32}{'named':<16}{'alerts after fix'}")
    for r in res["fails"]:
        first = f"{day(r['first'])} (+{int(r['delay'])}d)" if r["first"] is not None else "-"
        tail = f"{r['tail']} days" if r["tail"] else "stopped at once"
        wg = f"  [+{r['wrong_group']} wrong-group alert]" if r["wrong_group"] else ""
        print(f"{r['id']:<4}{r['cause']:<17}{r['groups']:<10}{str(r['start']) + '-' + str(r['end']):<10}{first:<16}{r['result']:<32}{r['named']:<16}{tail}{wg}")
    print("\nBENIGN EVENTS - alarming-looking but not faults; quiet is best, 'explained as input' is acceptable\n")
    print(f"{'id':<4}{'type':<13}{'groups':<10}{'days':<10}{'outcome'}")
    for r in res["benign"]:
        print(f"{r['id']:<4}{r['cause']:<13}{r['groups']:<10}{str(r['start']) + '-' + str(r['end']):<10}{r['status']}")
    print(f"\nFALSE ALARMS in quiet periods (alerts no event explains): {res['false_alarms']} episode(s) over {res['quiet_days']} quiet days")
    for r in res["episodes"]:
        tag = "explained as input - fine" if r["explained"] else "FALSE ALARM"
        print(f"   {day(r['t'])} (day {r['t']}) {r['groups']:<24} near: {r['owner']:<16} named: {r['labels']:<22} {tag}")
    print(f"\nShare of windows in the borderline band (would go to the autoencoder): {100 * res['escalation']:.1f}%")


def aggregate(results):
    rows = []
    fail_ids = [r["id"] for r in results[0]["fails"]]
    for fid in fail_ids:
        rs = [next(r for r in res["fails"] if r["id"] == fid) for res in results]
        det = [r for r in rs if r["detected"]]
        rows.append(dict(id=fid, cause=rs[0]["cause"], detect=100 * len(det) / len(rs),
                         delay=float(np.median([r["delay"] for r in det])) if det else np.nan,
                         cause_correct=100 * np.mean([r["exact"] for r in rs]),
                         tail=float(np.median([r["tail"] for r in rs]))))
    fails = pd.DataFrame(rows)
    brows = []
    for bid in [r["id"] for r in results[0]["benign"]]:
        st = [next(r for r in res["benign"] if r["id"] == bid)["status"] for res in results]
        brows.append(dict(id=bid, quiet=100 * np.mean([s == "quiet" for s in st]),
                          explained=100 * np.mean([s == "explained as input" for s in st]),
                          false_alarm=100 * np.mean([s.startswith("FALSE") for s in st])))
    ben = pd.DataFrame(brows)
    fa = sum(r["false_alarms"] for r in results)
    qd = sum(r["quiet_days"] for r in results)
    return fails.round(1), ben.round(1), fa, qd


def plot_timeline(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds, mon, n, alerts = res["ds"], res["mon"], res["n"], res["alerts"]
    fig, axes = plt.subplots(G, 1, figsize=(13, 6.4), sharex=True)
    for g, ax in enumerate(axes):
        r = n[g] / mon.upper_g[g]
        for e in ds.events:
            if e.in_train or (e.groups and g not in e.groups and e.cause != "model+retrieval" and e.kind == "benign"):
                continue
            if e.kind == "failure" and e.cause == "retrieval" and g not in e.groups:
                continue
            ax.axvspan(e.start, e.end + 1, color="#d9534f" if e.kind == "failure" else "#8fa8c8", alpha=0.22, lw=0)
            ax.text((e.start + e.end) / 2 + 0.5, 0.97, e.id, transform=ax.get_xaxis_transform(), ha="center",
                    va="top", fontsize=8, color="#7a1f1f" if e.kind == "failure" else "#2c4a73")
        ax.plot(range(N_NORMAL, T_TOTAL), r[N_NORMAL:], lw=1.1, color="#1f4e8c")
        ax.plot(range(0, N_NORMAL), r[:N_NORMAL], lw=0.8, color="#9aa5b1")
        ax.axhline(1.0, ls="--", c="red", lw=1.1)
        ax.axvline(N_NORMAL, c="black", lw=1)
        for t, gg in alerts:
            if gg == g:
                ax.plot(t, r[t], "v", color="red", ms=7)
        ax.set_yscale("log")
        ax.set_ylim(0.02, max(4.0, r[N_NORMAL:].max() * 1.5))
        ax.set_ylabel(GROUPS[g])
    axes[0].set_title("Score / alert line per group over 450 days.  Red bands = real failures, blue bands = benign events, "
                      "red triangles = alerts, black line = end of training", fontsize=10, loc="left")
    axes[-1].set_xlabel("day")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print("saved", path)


METHOD_NAMES = {"pca": "PCA only (original)", "ae": "Autoencoder only", "either": "PCA or AE fires",
                "both": "PCA and AE agree"}


def compare_table(by_method):
    """One row per method: how each failure and each benign event was handled, plus false alarms."""
    rows = []
    for m, results in by_method.items():
        fails, ben, fa, qd = aggregate(results)
        f, b = fails.set_index("id"), ben.set_index("id")
        row = {"method": METHOD_NAMES.get(m, m)}
        for fid in f.index:
            d = f.loc[fid, "delay"]
            row[fid + " caught%"] = f.loc[fid, "detect"]
            row[fid + " cause%"] = f.loc[fid, "cause_correct"]
            row[fid + " days"] = d
        for bid in ("B1", "B2", "B3", "B4"):
            row[bid + " false%"] = b.loc[bid, "false_alarm"]
        row["false alarms/100d"] = round(100 * fa / qd, 2)
        row["to 2nd look%"] = round(100 * float(np.mean([r["escalation"] for r in results])), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def print_compare(by_method, title, narrow=False):
    df = compare_table(by_method)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)
    print("\nFAILURES   caught% = share of datasets where it was caught, cause% = exact cause named, days = median days to first alert\n")
    fcols = [c for c in df.columns if c.startswith("F")]
    if narrow:                                   # two half-width tables so each fits one screenshot
        for pair in (("F1", "F2"), ("F3", "F4")):
            print(df[["method"] + [c for c in fcols if c.startswith(pair)]].to_string(index=False) + "\n")
    else:
        print(df[["method"] + fcols].to_string(index=False))
    print("\nFALSE ALARMS   false% = share of datasets where a benign event raised a fault label (want 0)\n")
    cols = ["method"] + [c for c in df.columns if c.startswith("B")] + ["false alarms/100d", "to 2nd look%"]
    print(df[cols].to_string(index=False))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=N_VARIANTS, help="how many variants to add (0 = canonical only)")
    ap.add_argument("--holdout", action="store_true", help="evaluate the 20 held-out variants (11-30) instead")
    ap.add_argument("--fresh", action="store_true", help="evaluate 20 brand-new variants (31-50), generated on the spot")
    ap.add_argument("--methods", default="pca", help="comma list from: pca, ae, either, both  (e.g. pca,ae,either,both)")
    ap.add_argument("--peer", action="store_true", help="add the group-versus-peers check for naming a retrieval fault")
    ap.add_argument("--ewma", type=float, default=None, help="accumulate evidence over days, e.g. 0.2 (extra method)")
    ap.add_argument("--narrow", action="store_true", help="print the comparison as narrower tables (easier to screenshot)")
    ap.add_argument("--robust-ctx", action="store_true", help="keep only real weekday/traffic dependencies; learn how noise grows when traffic is low")
    ap.add_argument("--cusum", action="store_true", help="add the cumulative-sum check for slow, steady declines")
    ap.add_argument("--cusum-k", type=float, default=1.0, help="size (in sigmas) of a sustained shift the CUSUM check ignores")
    ap.add_argument("--no-context", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--persist", type=int, default=3)
    ap.add_argument("--upper-scale", type=float, default=1.0, help="make the alert line more conservative")
    a = ap.parse_args()
    use_ctx = not a.no_context
    methods = a.methods.split(",")
    kw = dict(persist=a.persist, ewma=a.ewma, upper_scale=a.upper_scale, peer=a.peer, use_ae=any(m != "pca" for m in methods),
              robust_ctx=a.robust_ctx, cusum=a.cusum, cusum_k=a.cusum_k)

    def evaluate_ids(ids):
        by_method, overfit = {m: [] for m in methods}, []
        for v in ids:
            ds = load_dataset(v)
            ctx = ds.ctx if use_ctx else None
            mon = Monitor(**kw).fit(ds.data, ctx, n_train=N_NORMAL)
            if mon.ae is not None:
                overfit.append(mon.ae.overfit_ratio)
            for m in methods:
                mon.set_method(m)
                by_method[m].append(run_dataset(v, use_ctx, fitted=(ds, mon, ctx)))
        return by_method, overfit

    first = methods[0]
    canon_by, canon_over = evaluate_ids([0])
    if not (a.holdout or a.fresh):
        print(f"[canonical dataset shown for method: {METHOD_NAMES.get(first, first)}]")
        print_canonical(canon_by[first][0])
    if a.plot:
        for m in methods:
            plot_timeline(canon_by[m][0], f"outputs/dataset_timeline_{m}.png")
    if a.variants or a.holdout or a.fresh:
        ids = range(N_VARIANTS + N_HOLDOUT + 1, N_VARIANTS + 2 * N_HOLDOUT + 1) if a.fresh else (range(N_VARIANTS + 1, N_VARIANTS + N_HOLDOUT + 1) if a.holdout else range(1, a.variants + 1))
        for v in ids:
            if v > N_VARIANTS + N_HOLDOUT and not os.path.exists(_paths(v)[0]):
                save(build(v))
        rest_by, rest_over = evaluate_ids(ids)
        by_method = {m: ([] if (a.holdout or a.fresh) else canon_by[m]) + rest_by[m] for m in methods}
        n_ds = len(by_method[first])
        label = "fresh variants 31-50, never used for any decision" if a.fresh else ("held-out variants 11-30" if a.holdout else f"canonical + {a.variants} development variants")
        extras = ((" + peer check" if a.peer else "") + (f" + EWMA {a.ewma}" if a.ewma else "") + (" + robust context" if a.robust_ctx else "")
                  + (" + CUSUM" if a.cusum else "") + ("" if use_ctx else ", no context adjustment"))
        df = print_compare(by_method, f"ACROSS {n_ds} DATASETS ({label}){extras}", narrow=a.narrow)
        over = ([] if (a.holdout or a.fresh) else canon_over) + rest_over
        if over:
            print(f"\nAutoencoder overfitting check: error on days it trained on / error on days it did not = "
                  f"{np.mean(over):.2f}  (1.0 = no overfitting; far below 1 = memorising)")
        os.makedirs("outputs", exist_ok=True)
        tag = (("_fresh" if a.fresh else "") + ("_holdout" if a.holdout else "") + ("_peer" if a.peer else "") + ("_ewma" if a.ewma else "") + ("_noctx" if a.no_context else "")
               + ("_robust" if a.robust_ctx else "") + ("_cusum" if a.cusum else ""))
        df.to_csv(f"outputs/dataset_method_comparison{tag}.csv", index=False)
