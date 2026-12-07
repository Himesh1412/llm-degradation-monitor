"""Run the PCA monitor on every synthetic scenario and report the metrics.

    python evaluate.py                  # 20 seeds (0-19)
    python evaluate.py --seeds 5 --first-seed 100     # separate seeds, e.g. for tuning
    python evaluate.py --plot model large 3            # save a picture of one run
"""
import argparse
import os
import numpy as np
import pandas as pd

from scenarios_synthetic import (GROUPS, SCENARIOS, SIZES, ONSET, N_NORMAL, T_TOTAL, generate)
from detector import Monitor, Router

DEGRADING = {"model", "retrieval", "both", "gradual"}


def analyse(scenario, size, seed, **mon_kw):
    """Run the monitor on one synthetic run and keep everything needed to score or explain it."""
    run = generate(scenario, size, seed)
    mon = Monitor(**mon_kw).fit(run.data)
    n = mon.scores(run.data)
    alerts = mon.alerts(n)
    clean = [a for a in alerts if a[0] < ONSET]
    post = [a for a in alerts if a[0] >= ONSET]

    labels, affected, info, t_label = set(), [], {}, None
    if post:
        t_label = min(post[0][0] + mon.label_lag, T_TOTAL - 1)
        labels, affected, info = mon.diagnose(run.data, n, t_label)
    if post and not labels:
        labels = {"unexplained"}                       # an alert fired but no cause could be named
    shift = mon.input_shift(run.data, ONSET)
    predicted = labels | ({"input"} if shift else set())
    return dict(run=run, mon=mon, n=n, alerts=alerts, clean=clean, post=post, labels=labels,
                affected=affected, info=info, t_label=t_label, shift=shift, predicted=predicted)


def run_one(scenario, size, seed, **mon_kw):
    A = analyse(scenario, size, seed, **mon_kw)
    run, mon, n, clean, post, predicted = A["run"], A["mon"], A["n"], A["clean"], A["post"], A["predicted"]

    relevant = post
    if scenario == "retrieval":
        relevant = [a for a in post if a[1] in run.groups]
    wrong_group = scenario == "retrieval" and any(a[1] not in run.groups for a in post)
    named = predicted - {"unexplained"}                # causes the system actually claimed

    return dict(
        scenario=scenario, size=run.size, seed=seed, recipe=run.recipe,
        truth="+".join(sorted(run.causes)) or "-",
        predicted="+".join(sorted(predicted)) or "-",
        detected=bool(relevant) if scenario in DEGRADING else np.nan,
        delay=(relevant[0][0] - ONSET) if (relevant and scenario in DEGRADING) else np.nan,
        exact=named == run.causes,
        missed=bool(run.causes - named),
        spurious=bool(named - run.causes),
        unexplained="unexplained" in predicted,
        clean_alarm=bool(clean),
        post_alarm=bool(post),
        wrong_group=wrong_group,
        escalation=mon.escalation_rate(n, N_NORMAL, ONSET),
    )


def summarise(df):
    rows = []
    for scn in SCENARIOS:
        for size in (["-"] if scn == "none" else SIZES):
            g = df[(df["scenario"] == scn) & (df["size"] == size)]
            if g.empty:
                continue
            deg = scn in DEGRADING
            rows.append({
                "scenario": scn, "size": size, "runs": len(g),
                "detect%": 100 * g["detected"].astype(float).mean() if deg else np.nan,
                "delay(med)": g["delay"].median() if deg else np.nan,
                "exact%": 100 * g["exact"].mean(),
                "missed%": 100 * g["missed"].mean(),
                "spurious%": 100 * g["spurious"].mean(),
                "unexplained%": 100 * g["unexplained"].mean(),
                "clean_alarm%": 100 * g["clean_alarm"].mean(),
                "wrong_grp%": 100 * g["wrong_group"].mean(),
                "to_AE%": 100 * g["escalation"].mean(),
            })
    return pd.DataFrame(rows).round(1)


def router_check(seed=0, dim=8):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((len(GROUPS), dim)) * 3
    X = np.vstack([c + 0.8 * rng.standard_normal((200, dim)) for c in centers])
    y = np.repeat(np.arange(len(GROUPS)), 200)
    r = Router().fit(X, y)
    Xt = np.vstack([c + 0.8 * rng.standard_normal((500, dim)) for c in centers])
    yt = np.repeat(np.arange(len(GROUPS)), 500)
    pred = r.route(Xt)
    new_center = centers.mean(0) + 4.0                      # a topic nobody has asked about
    new = r.route(new_center + 0.8 * rng.standard_normal((500, dim)))
    return dict(correct_group=float((pred == yt).mean()), seen_topic_flagged_new=float((pred == -1).mean()),
                new_topic_flagged_new=float((new == -1).mean()))


SIGNAL_NAMES = ["relevance", "length", "latency", "cost"]
CAUSE_TEXT = {"model": "model drift (the model itself changed)",
              "retrieval": "retrieval drift (reference material went stale)",
              "input": "input drift (the questions changed - not a fault)"}


def _truth_text(run):
    if not run.causes:
        return "nothing (healthy run)"
    parts = []
    for c in sorted(run.causes):
        local = c in ("retrieval", "input") and run.groups
        where = (" in " + ", ".join(GROUPS[g] for g in run.groups)) if local else " in all groups"
        extra = f", recipe '{run.recipe}'" if c == "model" else ""
        parts.append(f"{c} drift{where}{extra}")
    return " + ".join(parts)


def _verdict(A):
    """One-line outcome in plain words: (headline, ok?)."""
    run, post = A["run"], A["post"]
    predicted = A["predicted"] - {"unexplained"}      # causes actually claimed
    unexplained = "unexplained" in A["predicted"]
    degrading = run.scenario in DEGRADING
    relevant = [a for a in post if run.scenario != "retrieval" or a[1] in run.groups]
    if not run.causes:
        msg = "CORRECT SILENCE - nothing injected and no alert" if not post else "FALSE ALARM - nothing was injected but an alert fired"
        return msg, not post
    if degrading and not relevant:
        return "NOT DETECTED - no group stayed above its alert line for long enough", False
    if degrading:
        ok = predicted == run.causes
        if ok:
            return "DETECTED, cause CORRECT", True
        if not predicted:
            return "DETECTED, but the cause stays UNEXPLAINED (not enough evidence to name one)", False
        return f"DETECTED, but the cause named was {sorted(predicted)} (true: {sorted(run.causes)})", False
    bad = predicted - run.causes                      # input drift: any fault label is a wrong alert
    if bad:
        return f"WRONG ALERT - input drift was reported as {sorted(bad)}", False
    if unexplained:
        return "ALERT with no cause named - input drift was not recognised as the reason", False
    return ("INPUT SHIFT recognised, no false alert" if "input" in predicted
            else "Input shift too small to notice - harmless, no alert"), True


def explain_run(scenario, size, seed, **mon_kw):
    """Plain-language report for one run. Returns (text, analysis, headline)."""
    A = analyse(scenario, size, seed, **mon_kw)
    run, mon, n, post, clean = A["run"], A["mon"], A["n"], A["post"], A["clean"]
    head, ok = _verdict(A)
    L = [f"RUN  {scenario} / {size} / seed {seed}",
         f"Injected at window {ONSET}: {_truth_text(run)}",
         "-" * 72,
         f"RESULT: {head}"]
    if post:
        t, g = post[0]
        L.append(f"  first alert: window {t} ({t - ONSET} windows after the injection), group '{GROUPS[g]}'")
    L.append(f"  before the injection (windows {N_NORMAL}-{ONSET - 1}): " +
             ("no alerts" if not clean else f"{len(clean)} false alert(s) at windows " + ", ".join(str(a[0]) for a in clean)))
    def streak(mask):
        best = run_len = 0
        for v in mask:
            run_len = run_len + 1 if v else 0
            best = max(best, run_len)
        return best

    L += ["", "How far each group moved.  score/line: 1.0 = exactly on the alert line, above 1 = abnormal.",
          f"An alert needs the score to stay above the line for {mon.persist} windows in a row (one spike is not enough).",
          f"  {'group':<10}{'peak before':>12}{'peak after':>12}{'longest streak above line':>30}   alerted?",
          f"  {'':<10}{'':>12}{'':>12}{'before':>14}{'after':>10}"]
    for g in range(len(GROUPS)):
        up = mon.upper_g[g]
        al = [a[0] for a in post if a[1] == g]
        sb = streak(n[g, N_NORMAL:ONSET] >= up)
        sa = streak(n[g, ONSET:] >= up)
        L.append(f"  {GROUPS[g]:<10}{n[g, N_NORMAL:ONSET].max() / up:>12.2f}{n[g, ONSET:].max() / up:>12.2f}"
                 f"{sb:>14}{sa:>10}   " + (f"yes, window {al[0]}" if al else "no"))
    L.append("")
    if A["info"]:
        L.append(f"Which signals drove the score (checked at window {A['t_label']}, share of the score):")
        for g, d in A["info"].items():
            pos = np.maximum(d["phi"], 0)
            sh = pos / pos.sum() if pos.sum() > 0 else pos
            L.append(f"  {GROUPS[g]:<10}" + "  ".join(f"{nm} {100 * v:.0f}%" for nm, v in zip(SIGNAL_NAMES, sh)))
        gen = [g for g, d in A["info"].items() if d["gen"] >= mon.gen_share_min]
        rel = [GROUPS[g] for g, d in A["info"].items() if d["rel"] >= mon.rel_share_min]
        why = []
        if len(gen) >= mon.breadth_min:
            why.append(f"length/latency/cost moved together in {len(gen)} groups -> model drift")
        if rel:
            why.append(f"relevance dropped in {', '.join(rel)} -> retrieval drift (or input drift if the wording also moved)")
        L.append("  reasoning: " + ("; ".join(why) if why else "no clear spread or signal to name a cause"))
        L.append("")
    L.append("Cause named by the system: " + (", ".join(CAUSE_TEXT.get(c, "unexplained (alert, but no cause could be named)")
                                                       for c in sorted(A["predicted"])) or "none (no alert)"))
    L.append("True cause:                " + (", ".join(CAUSE_TEXT.get(c, c) for c in sorted(run.causes)) or "none"))
    if A["shift"]:
        t, gs = A["shift"]
        L.append(f"Question wording drifted far from normal in: {', '.join(GROUPS[g] for g in gs)} (from window {t})")
    L += ["", "OUTCOME: " + ("OK" if ok else "CHECK - the system's answer does not match what was injected")]
    return "\n".join(L), A, head


def plot_run(scenario, size, seed, path, **mon_kw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _, A, head = explain_run(scenario, size, seed, **mon_kw)
    run, mon, n, alerts = A["run"], A["mon"], A["n"], A["alerts"]
    fig, axes = plt.subplots(len(GROUPS), 1, figsize=(9.5, 5.4), sharex=True)
    for g, ax in enumerate(axes):
        r = n[g] / mon.upper_g[g]                       # 1.0 = the alert line for every group
        ax.axvspan(ONSET, T_TOTAL - 1, color="#f3e4d5", alpha=0.5, lw=0)
        ax.plot(range(N_NORMAL, T_TOTAL), r[N_NORMAL:], lw=1.3, color="#2b6cb0")
        ax.axhline(1.0, ls="--", c="red", lw=1.2)
        ax.axhline(mon.lower_g[g] / mon.upper_g[g], ls=":", c="orange", lw=1.2)
        for t, gg in alerts:
            if gg == g:
                ax.plot(t, r[t], "rv", ms=8)
        ax.set_yscale("log")
        ax.set_ylim(0.02, max(3.0, r[N_NORMAL:].max() * 1.3))
        ax.set_ylabel(GROUPS[g] + ("\n(injected)" if g in run.groups else ""), fontsize=9)
        ax.text(0.995, 0.82, f"worst after: {r[ONSET:].max():.1f}x the line", transform=ax.transAxes, ha="right", fontsize=8.5)
    axes[0].text(0.01, 0.82, "red dashed = alert line (1.0)   orange dotted = borderline line   red triangle = alert",
                 transform=axes[0].transAxes, fontsize=8)
    axes[0].set_title(f"{scenario}/{size} seed {seed}  |  injected: {_truth_text(run)}\nRESULT: {head}", fontsize=10, loc="left")
    axes[-1].set_xlabel("window   (shaded area = after the injection starts)")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print("saved", path)


READING_GUIDE = """
How to read the table (each row = one scenario and failure size, averaged over all seeds)
  detect%       share of runs where a real failure was caught            - want high
  delay(med)    windows between the injection and the first alert        - want low
  exact%        share of runs where the cause named = the true cause     - want high
  missed%       share of runs where a true cause was not named           - want low
  spurious%     share of runs where a WRONG cause was named             - want low
  unexplained%  share of runs with an alert but no cause named           - want low (not a wrong claim)
  clean_alarm%  runs with a false alert BEFORE any injection             - want 0
  wrong_grp%    retrieval runs where an alert fired in the wrong group   - want 0
  to_AE%        share of windows that would go to the autoencoder        - about 5% by design
Check first: the 'none' row (must stay quiet) and the 'input' rows (a harmless shift must not raise a fault).
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--plot", nargs=3, metavar=("SCENARIO", "SIZE", "SEED"), help="picture of one run")
    ap.add_argument("--explain", nargs=3, metavar=("SCENARIO", "SIZE", "SEED"),
                    help="plain-language report + picture of one run")
    ap.add_argument("--upper-scale", type=float, default=1.0)
    ap.add_argument("--persist", type=int, default=3)
    a = ap.parse_args()

    one = a.explain or a.plot
    if one:
        scn, size, seed = one[0], one[1], int(one[2])
        kw1 = dict(upper_scale=a.upper_scale, persist=a.persist)
        if a.explain:
            print(explain_run(scn, size, seed, **kw1)[0])
        plot_run(scn, size, seed, f"outputs/run_{scn}_{size}_{seed}.png", **kw1)
        raise SystemExit

    kw = dict(upper_scale=a.upper_scale, persist=a.persist)
    rows = []
    for seed in range(a.first_seed, a.first_seed + a.seeds):
        rows.append(run_one("none", "-", seed, **kw))
        for scn in SCENARIOS[1:]:
            for size in SIZES:
                rows.append(run_one(scn, size, seed, **kw))
    df = pd.DataFrame(rows)
    os.makedirs("outputs", exist_ok=True)
    df.to_csv("outputs/results_pca_runs.csv", index=False)
    summ = summarise(df)
    summ.to_csv("outputs/results_pca_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.to_string(index=False))
    print(READING_GUIDE)
    print("router check:", {k: round(v, 3) for k, v in router_check().items()})
