"""Step 5 evaluation: run the monitor on a 450-day timeline built from REAL answers (data_real/traces.csv).

Each day, each topic group answers 12 questions drawn from its pool. The answers come from the recorded
real runs of whichever service condition is active that day, so every number (length, latency, cost,
retrieval relevance, question wording) was measured on a real model. The faults are scheduled on known days:

  R1  180-199  all groups   model silently replaced by a compressed (8-bit) copy        model drift
  R2  230-259  privacy      index loses four of its six documents                     retrieval drift
  R3  280-294  all groups   model downgraded to GPT-2                                  model drift
  R4  320-349  all groups   hidden instruction changed to "answer in one sentence"     model drift
  R5  370-399  login        half of the questions turn to single sign-on / admin       input drift (harmless)
  R6  420-440  all groups   compressed model AND the stale privacy index              model + retrieval

The monitor learns from days 0-149 (healthy service only) and is then scored against this answer key.
Days are re-drawn with different random seeds to give several replays of the same story.

    python real_test.py                       # 10 replays, 4 methods, with the peer check
    python real_test.py --replays 1 --plot    # one replay and the timeline picture
"""
import argparse
import os
import numpy as np
import pandas as pd

import evaluate_dataset as ed
from detector import Monitor
from make_data import GROUPS, N_NORMAL, T_TOTAL, Dataset, Event, REL, LEN, LAT, COST, WORD

TRACES = "data_real/traces.csv"
N_Q = 12                                   # questions answered per group per day
SIGNALS = ["relevance", "length", "latency", "cost", "wording"]
SIGNALS_FAITH = SIGNALS + ["faith"]
PRIVACY, LOGIN = GROUPS.index("privacy"), GROUPS.index("login")


def schedule_quality():
    """Faults that degrade answer quality while leaving length and speed nearly alone: a raised sampling temperature."""
    def E(id, kind, cause, groups, start, end, recipe, note):
        return Event(id, kind, cause, groups, start, end, "abrupt", 0, 1.0, recipe, note, False)
    return [
        E("Q1", "failure", "model", [], 180, 229, "temp1.0", "hidden sampling temperature raised to 1.0"),
        E("Q2", "failure", "model", [], 280, 329, "temp1.4", "hidden sampling temperature raised to 1.4"),
    ]


QUALITY_COND = {"Q1": "H_t10", "Q2": "H_t14"}


def schedule(scenario="main"):
    if scenario == "quality":
        return schedule_quality()
    def E(id, kind, cause, groups, start, end, recipe, note):
        return Event(id, kind, cause, groups, start, end, "abrupt", 0, 1.0, recipe, note, False)
    return [
        E("R1", "failure", "model", [], 180, 199, "int8", "model silently replaced by a compressed 8-bit copy"),
        E("R2", "failure", "retrieval", [PRIVACY], 230, 259, "-", "privacy index loses four of its six documents"),
        E("R3", "failure", "model", [], 280, 294, "gpt2", "model downgraded to GPT-2"),
        E("R4", "failure", "model", [], 320, 349, "prompt", "hidden instruction changed to one short sentence"),
        E("R5", "benign", "input", [LOGIN], 370, 399, "shift", "login customers ask about single sign-on and admin controls"),
        E("R6", "failure", "model+retrieval", [PRIVACY], 420, 440, "int8", "compressed model and the stale privacy index together"),
    ]


def load_traces(path=TRACES, faith=False):
    if faith:
        path = "data_real/traces_scored.csv"
    t = pd.read_csv(path).fillna({"text": ""})
    cols = SIGNALS_FAITH if faith else SIGNALS
    arr = {}                                                      # arr[condition][group] -> (questions, signals)
    for (cond, g), d in t.groupby(["condition", "group"]):
        d = d.sort_values("qid")
        arr.setdefault(cond, {})[g] = d[cols].to_numpy(float)
    return t, arr


def condition_for(day, g, events):
    """Which recorded service condition is active for this group on this day."""
    cond = "A_healthy"
    for e in events:
        if not (e.start <= day <= e.end):
            continue
        if e.id in QUALITY_COND:
            cond = QUALITY_COND[e.id]
        elif e.id == "R1":
            cond = "B_int8"
        elif e.id == "R2" and g == PRIVACY:
            cond = "F_stale"
        elif e.id == "R3":
            cond = "C_gpt2"
        elif e.id == "R4":
            cond = "D_brief"
        elif e.id == "R6":
            cond = "G_int8_stale" if g == PRIVACY else "B_int8"
    return cond


def build_timeline(arr, seed, scenario="main"):
    events = schedule(scenario)
    rng = np.random.default_rng(5000 + seed)
    G = len(GROUPS)
    n_sig = next(iter(next(iter(arr.values())).values())).shape[1]
    data = np.zeros((G, T_TOTAL, n_sig))
    for t in range(T_TOTAL):
        for g, name in enumerate(GROUPS):
            idx = rng.integers(0, 24, size=N_Q)                    # the same questions for every condition (paired)
            cond = condition_for(t, g, events)
            rows = arr[cond][name][idx]
            if g == LOGIN and 370 <= t <= 399:                     # R5: half the day's questions are the new kind
                shifted = arr["S_shifted"][name][rng.integers(0, len(arr["S_shifted"][name]), size=N_Q // 2)]
                rows = np.vstack([rows[:N_Q // 2], shifted])
            data[g, t] = np.nanmean(rows, axis=0)
    ds = Dataset(data=data, ctx=np.zeros((G, T_TOTAL, 7)), events=events, variant=seed,
                 requests=np.full((G, T_TOTAL), float(N_Q)))
    return ds


def effect_table(t):
    """What each condition does to each signal: the real-answer analogue of the simulated event table."""
    base = t[t.condition == "A_healthy"]
    rows = []
    names = {"A_healthy": "Healthy service (TinyLlama)", "B_int8": "Compressed 8-bit model", "C_gpt2": "GPT-2 downgrade",
             "D_brief": "Hidden instruction: one sentence", "F_stale": "Stale privacy index (4 of 6 docs missing)",
             "G_int8_stale": "Compressed model + stale privacy index", "S_shifted": "New kind of login questions"}
    for cond, label in names.items():
        d = t[t.condition == cond]
        ref = base[base.group.isin(d.group.unique())] if cond not in ("A_healthy",) else base
        row = {"Condition": label, "answers": len(d)}
        for sig in SIGNALS:
            row[sig] = d[sig].mean()
        row["vs healthy"] = " / ".join(f"{sig[:3]} {100 * (d[sig].mean() / ref[sig].mean() - 1):+.0f}%"
                                       for sig in ("relevance", "length", "latency", "cost"))
        rows.append(row)
    return pd.DataFrame(rows)


def method_table(by_method):
    """One row per method: caught%, cause% and median delay for each fault, plus false alarms."""
    out = []
    for m, results in by_method.items():
        fails, ben, fa, qd = ed.aggregate(results)
        f, b = fails.set_index("id"), ben.set_index("id")
        row = {"method": ed.METHOD_NAMES.get(m, m)}
        for fid in f.index:
            row[f"{fid} caught%"] = f.loc[fid, "detect"]
            row[f"{fid} cause%"] = f.loc[fid, "cause_correct"]
            row[f"{fid} days"] = f.loc[fid, "delay"]
        for bid in b.index:
            row[f"{bid} false%"] = b.loc[bid, "false_alarm"]
            row[f"{bid} quiet%"] = b.loc[bid, "quiet"]
        row["false alarms/100d"] = round(100 * fa / qd, 2)
        out.append(row)
    return pd.DataFrame(out)


def quality_comparison(arr, replays, cusum):
    """Hidden-temperature faults, judged with and without the faithfulness signal."""
    variants = {"4 signals (no faithfulness)": [0, 1, 2, 3], "5 signals (+ faithfulness)": [0, 1, 2, 3, 5]}
    out, per = {k: [] for k in variants}, {}
    for seed in range(replays):
        ds = build_timeline(arr, seed, "quality")
        for name, cols in variants.items():
            mon = Monitor(persist=3, peer=True, cusum=cusum, cusum_k=1.0, response_cols=cols).fit(ds.data, None, n_train=N_NORMAL)
            out[name].append(ed.run_dataset(seed, False, fitted=(ds, mon, None)))
    rows = []
    for name, results in out.items():
        fails, _, fa, qd = ed.aggregate(results)
        f = fails.set_index("id")
        row = {"signals": name}
        for fid in f.index:
            row[f"{fid} caught%"], row[f"{fid} cause%"], row[f"{fid} days"] = f.loc[fid, "detect"], f.loc[fid, "cause_correct"], f.loc[fid, "delay"]
        row["false alarms/100d"] = round(100 * fa / qd, 2)
        rows.append(row)
    return pd.DataFrame(rows), out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--replays", type=int, default=10)
    ap.add_argument("--methods", default="pca,ae,either,both")
    ap.add_argument("--no-peer", action="store_true")
    ap.add_argument("--cusum", action="store_true", help="add the cumulative-sum check for slow declines")
    ap.add_argument("--scenario", choices=["main", "quality"], default="main")
    ap.add_argument("--faith", action="store_true", help="use the faithfulness score as a fifth signal (main scenario)")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--narrow", action="store_true")
    a = ap.parse_args()
    methods = a.methods.split(",")
    os.makedirs("outputs", exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    if a.scenario == "quality":
        traces, arr = load_traces(faith=True)
        tab, out = quality_comparison(arr, a.replays, a.cusum)
        tab.to_csv("outputs/real_quality_comparison.csv", index=False)
        print(f"QUALITY-ONLY FAULTS (hidden sampling temperature raised), {a.replays} replays, PCA method\n")
        print(tab.to_string(index=False))
        if a.plot:
            ed.plot_timeline(out["5 signals (+ faithfulness)"][0], "outputs/real_quality_timeline.png")
        raise SystemExit

    traces, arr = load_traces(faith=a.faith)
    eff = effect_table(traces)
    eff.round(3).to_csv("outputs/real_condition_effects.csv", index=False)
    print("WHAT EACH CONDITION DOES TO THE REAL SIGNALS (mean over the recorded answers)\n")
    print(eff.round(2).to_string(index=False))

    cols = [0, 1, 2, 3, 5] if a.faith else None
    by_method = {m: [] for m in methods}
    first = None
    for seed in range(a.replays):
        ds = build_timeline(arr, seed)
        mon = Monitor(persist=3, peer=not a.no_peer, use_ae=any(m != "pca" for m in methods), cusum=a.cusum, cusum_k=1.0,
                      response_cols=cols).fit(ds.data, None, n_train=N_NORMAL)
        for m in methods:
            mon.set_method(m)
            res = ed.run_dataset(seed, False, fitted=(ds, mon, None))
            by_method[m].append(res)
            if seed == 0 and m == methods[0]:
                first = res
    print("\n" + "=" * 100)
    print(f"REAL-ANSWER TEST, replay 0, method: {ed.METHOD_NAMES.get(methods[0], methods[0])}   (training days 0-149)")
    print("=" * 100)
    ed.print_canonical(first)
    if a.plot:
        ed.plot_timeline(first, "outputs/real_timeline.png")

    tab = method_table(by_method)
    tab.to_csv("outputs/real_method_comparison.csv", index=False)
    print("\n" + "=" * 100)
    print(f"ACROSS {a.replays} REPLAYS OF THE SAME STORY (days re-drawn from the recorded answers)")
    print("=" * 100)
    fcols = [c for c in tab.columns if c[0] == "R" and ("caught" in c or "cause" in c or "days" in c) and c[:2] != "R5"]
    if a.narrow:
        for group in (("R1", "R2", "R3"), ("R4", "R6")):
            print(tab[["method"] + [c for c in fcols if c[:2] in group]].to_string(index=False) + "\n")
    else:
        print(tab[["method"] + fcols].to_string(index=False))
    print("\nHarmless event R5 (input drift) and false alarms:\n")
    print(tab[["method", "R5 quiet%", "R5 false%", "false alarms/100d"]].to_string(index=False))
