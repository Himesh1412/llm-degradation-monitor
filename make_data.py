"""Realistic multi-event telemetry dataset for the LLM-degradation monitor.

Not one injected failure per run: a continuous 450-day timeline per topic group,
with the everyday patterns real LLM-service telemetry has, benign events that
look alarming but are not faults, and real failures that start, spread, get
fixed and recover. Every event is written to events.csv with its true cause.

    python make_data.py             # writes data/ (canonical dataset + 10 variants + DATASET.md)

Files written:
    data/telemetry.csv, data/events.csv                 canonical dataset (variant 0)
    data/variants/telemetry_vNN.csv, events_vNN.csv     same story, jittered dates / sizes / groups
    data/DATASET.md                                     data card: patterns, columns, event table

Window = one day. Days 0-149 are the healthy training period (weekly rhythm, month-end
surges and everyday noise only); the monitor sees nothing but those days when it learns.
"""
import os
from dataclasses import dataclass
from datetime import date, timedelta
import numpy as np
import pandas as pd

GROUPS = ["billing", "login", "privacy", "shipping"]
SIGNALS = ["relevance", "length", "latency", "cost", "wording"]
REL, LEN, LAT, COST, WORD = range(5)
RESPONSE = [REL, LEN, LAT, COST]      # columns the anomaly model sees; WORD is context only

T_TOTAL = 450
N_NORMAL = 150
START = date(2025, 1, 6)              # a Monday
DATA_DIR = "data"
PRICE = 0.012                         # cost per output token (arbitrary units)
N_VARIANTS = 10                       # development variants 1-10
N_HOLDOUT = 20                        # held-out variants 11-30, not looked at while tuning

_P = {
    "billing":  dict(req=420, rel=0.80, length=220, lat=1.6, week=[1.00, 1.00, 1.00, 1.00, 0.95, 0.45, 0.40]),
    "login":    dict(req=900, rel=0.85, length=150, lat=1.2, week=[1.25, 1.05, 1.00, 1.00, 0.90, 0.50, 0.45]),
    "privacy":  dict(req=160, rel=0.74, length=260, lat=2.0, week=[1.00, 1.05, 1.05, 1.00, 0.95, 0.55, 0.50]),
    "shipping": dict(req=520, rel=0.82, length=180, lat=1.4, week=[0.95, 1.00, 1.00, 1.05, 1.15, 0.70, 0.60]),
}


@dataclass
class Event:
    id: str
    kind: str            # "failure" (the monitor should alert) or "benign" (it should not call it a fault)
    cause: str           # model | retrieval | model+retrieval | input | traffic | holiday | maintenance
    groups: list         # affected group indices; [] = all groups (for model+retrieval: the retrieval part)
    start: int           # first window, inclusive
    end: int             # last window, inclusive
    shape: str           # abrupt | ramp
    ramp: int
    magnitude: float
    recipe: str          # model: verbose|terse|slow|mismatch;  input: launch|monthend;  else "-"
    note: str
    in_train: bool = False

    @property
    def truth(self):
        """Causes the monitor is expected to name for this event."""
        if self.kind == "failure":
            return set(self.cause.split("+"))
        return {"input"} if self.cause == "input" else set()


@dataclass
class Dataset:
    data: np.ndarray       # (groups, windows, 5 signals)
    ctx: np.ndarray        # (groups, windows, 7): weekday dummies (Tue..Sun) + load ratio
    events: list
    variant: int
    requests: np.ndarray   # (groups, windows)


def _ar1(rng, n, phi):
    e = rng.standard_normal(n)
    x = np.zeros(n)
    x[0] = e[0]
    s = np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + s * e[t]
    return x


def _profile(ev, T):
    d = np.arange(T)
    inside = (d >= ev.start) & (d <= ev.end)
    s = np.zeros(T)
    if ev.shape == "ramp" and ev.ramp > 0:
        s[inside] = np.minimum(1.0, (d[inside] - ev.start + 1) / ev.ramp)
    else:
        s[inside] = 1.0
    return s


def schedule(variant=0):
    """Event schedule. Variant 0 is the canonical story; other variants jitter dates, sizes and groups."""
    r = np.random.default_rng(7000 + variant)
    canon = variant == 0
    j = (lambda x: x) if canon else (lambda x: x + int(r.integers(-4, 5)))
    mag = (lambda: 1.0) if canon else (lambda: float(r.uniform(0.7, 1.3)))
    pick = (lambda default, options=range(4): default) if canon else (lambda default, options=range(4): int(r.choice(list(options))))

    def E(id, kind, cause, groups, start, dur, shape="abrupt", ramp=0, m=1.0, recipe="-", note="", in_train=False):
        return Event(id, kind, cause, groups, start, start + dur - 1, shape, ramp, m, recipe, note, in_train)

    g_ret = pick(2)                                   # privacy
    g_launch = pick(1, [g for g in range(4) if g != g_ret])   # login
    g_ship = pick(3)                                  # shipping
    ev = [
        E("B1", "benign", "traffic", [], j(175), 7, m=mag(), note="flash-sale traffic surge: requests x2.2, latency rises with load"),
        E("B2", "benign", "maintenance", [], j(210), 1, m=mag(), note="one-day planned maintenance: latency x3 in every group"),
        E("F1", "failure", "model", [], j(235), 15, m=mag(), recipe="verbose" if canon else str(r.choice(["verbose", "slow"])),
          note="vendor swaps the model behind the API (answers get longer and pricier); rolled back after 15 days"),
        E("B3", "benign", "holiday", [], j(260), 7, m=mag(), note="holiday week: traffic x0.4, so every daily number is noisier"),
        E("F2", "failure", "retrieval", [g_ret], j(280), 60, "ramp", 40, mag(),
          note="knowledge base goes stale: relevance decays over 40 days until the index is rebuilt"),
        E("B4", "benign", "input", [g_launch], j(300), 31, "ramp", 5, mag(), "launch",
          "product launch: customers ask new kinds of questions, wording shifts for a month"),
        E("F3", "failure", "model", [], j(360), 35, "ramp", 20, mag(), "terse",
          note="canary rollout of a terser model: share of traffic ramps up over 20 days, then rolled back"),
        E("F4", "failure", "model+retrieval", [g_ship], j(415), 26, m=mag(), recipe="mismatch" if canon else str(r.choice(["mismatch", "verbose"])),
          note="prompt change (longer answers, same bill) while the shipping index is stale at the same time"),
    ]
    t, k = 0, 1
    while t < T_TOTAL:                                 # recurring: billing surge on the last days of every month
        d = START + timedelta(days=t)
        if d.day == 27:
            end = t
            while end + 1 < T_TOTAL and (START + timedelta(days=end + 1)).month == d.month:
                end += 1
            ev.append(E(f"M{k:02d}", "benign", "input", [0], t, end - t + 1, recipe="monthend",
                        note="month-end billing questions: billing traffic x1.6 and wording shifts", in_train=t < N_NORMAL))
            k += 1
            t = end + 1
        else:
            t += 1
    return ev


def build(variant=0):
    rng = np.random.default_rng(1000 + variant)
    T, G = T_TOTAL, len(GROUPS)
    events = schedule(variant)
    days = [START + timedelta(days=t) for t in range(T)]
    dow = np.array([d.weekday() for d in days])
    seas = 1 + 0.08 * np.sin(2 * np.pi * np.arange(T) / 365 + 0.5)       # slow annual rhythm in traffic
    data = np.zeros((G, T, 5))
    requests = np.zeros((G, T))
    profiles = {e.id: _profile(e, T) for e in events}

    for g, name in enumerate(GROUPS):
        p = _P[name]
        ar_load, ar_len, ar_rel, ar_w = (_ar1(rng, T, f) for f in (0.7, 0.6, 0.5, 0.8))
        mult, dwording = np.ones(T), np.zeros(T)
        for e in events:
            s = profiles[e.id]
            hit = (not e.groups) or (g in e.groups)
            if not hit:
                continue
            if e.cause == "traffic":
                mult *= 1 + 1.2 * e.magnitude * s
            elif e.cause == "holiday":
                mult *= 1 - 0.6 * e.magnitude * s
            elif e.cause == "input" and e.recipe == "launch":
                mult *= 1 + 0.3 * e.magnitude * s
                dwording += 0.15 * e.magnitude * s
            elif e.cause == "input" and e.recipe == "monthend":
                mult *= 1 + 0.6 * s
                dwording += 0.12 * s
        req = p["req"] * np.array(p["week"])[dow] * seas * np.exp(0.06 * ar_load) * mult
        req = np.maximum(np.round(req), 5)
        load = req / p["req"]                                               # load relative to a typical weekday
        ns = 1 / np.sqrt(np.maximum(load, 0.2))                             # fewer requests -> noisier daily average
        weekend = (dow >= 5).astype(float)

        wording = 0.30 + 0.03 * ar_w + 0.015 * weekend + 0.018 * ns * rng.standard_normal(T) + dwording
        length = p["length"] * (1 - 0.06 * weekend) * (1 + 0.04 * ar_len) * (1 + 0.025 * ns * rng.standard_normal(T))
        latency = p["lat"] * (1 + 0.35 * (load - 1)) * (1 + 0.03 * ar_len) + p["lat"] * 0.04 * ns * rng.standard_normal(T)
        cost = PRICE * length * (1 + 0.015 * rng.standard_normal(T))
        relevance = (p["rel"] + 0.012 * np.sin(2 * np.pi * np.arange(T) / 365 + g) + 0.01 * weekend + 0.015 * ar_rel
                     + 0.022 * ns * rng.standard_normal(T) - 0.25 * (wording - 0.30))

        for e in events:                                                    # faults and maintenance
            s = profiles[e.id]
            m = e.magnitude
            if e.cause == "maintenance":
                latency = latency * (1 + 2 * m * s)
            if "model" in e.cause.split("+"):
                if e.recipe == "verbose":
                    length, cost, latency = length * (1 + 0.35 * m * s), cost * (1 + 0.35 * m * s), latency * (1 + 0.20 * m * s)
                elif e.recipe == "terse":
                    length, cost, latency = length * (1 - 0.28 * m * s), cost * (1 - 0.28 * m * s), latency * (1 - 0.22 * m * s)
                elif e.recipe == "slow":
                    latency = latency * (1 + 0.6 * m * s)
                elif e.recipe == "mismatch":                                # longer answers, same bill
                    length, latency = length * (1 + 0.25 * m * s), latency * (1 + 0.08 * m * s)
            if "retrieval" in e.cause.split("+") and g in e.groups:
                relevance = relevance - 0.12 * m * s
                length, latency = length * (1 + 0.04 * m * s), latency * (1 + 0.03 * m * s)   # stale context -> padding

        sig = np.stack([relevance, length, latency, cost, wording], axis=1)
        sd = sig[:N_NORMAL].std(axis=0)
        glitch = rng.random(sig.shape) < 0.004                              # logging glitches / one-off outliers
        sig = sig + glitch * rng.choice([-1.0, 1.0], size=sig.shape) * 5 * sd
        sig[:, REL] = np.clip(sig[:, REL], 0, 1)
        sig[:, WORD] = np.clip(sig[:, WORD], 0, None)
        data[g], requests[g] = sig, req

    return _pack(data, requests, events, dow, variant)


def _context(dow, load):
    dummies = np.stack([(dow == d).astype(float) for d in range(1, 7)], axis=1)     # Monday = baseline
    return np.hstack([dummies, load[:, None]])


def _pack(data, requests, events, dow, variant):
    ctx = np.array([_context(dow, requests[g] / _P[GROUPS[g]]["req"]) for g in range(len(GROUPS))])
    return Dataset(data, ctx, events, variant, requests)


def _paths(variant, folder=DATA_DIR):
    if variant == 0:
        return os.path.join(folder, "telemetry.csv"), os.path.join(folder, "events.csv")
    v = os.path.join(folder, "variants")
    return os.path.join(v, f"telemetry_v{variant:02d}.csv"), os.path.join(v, f"events_v{variant:02d}.csv")


def save(ds, folder=DATA_DIR):
    tel_path, ev_path = _paths(ds.variant, folder)
    os.makedirs(os.path.dirname(tel_path), exist_ok=True)
    rows = []
    for g, name in enumerate(GROUPS):
        df = pd.DataFrame({
            "window": np.arange(T_TOTAL),
            "date": [(START + timedelta(days=t)).isoformat() for t in range(T_TOTAL)],
            "weekday": [(START + timedelta(days=t)).strftime("%a") for t in range(T_TOTAL)],
            "group": name,
            "requests": ds.requests[g].astype(int),
            "load_ratio": ds.requests[g] / _P[name]["req"],
            "relevance": ds.data[g][:, REL], "length": ds.data[g][:, LEN], "latency": ds.data[g][:, LAT],
            "cost": ds.data[g][:, COST], "wording": ds.data[g][:, WORD],
        })
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out = out.round({"load_ratio": 3, "relevance": 4, "length": 1, "latency": 3, "cost": 4, "wording": 4})
    out.to_csv(tel_path, index=False)
    pd.DataFrame([{
        "id": e.id, "kind": e.kind, "cause": e.cause,
        "groups": ";".join(GROUPS[g] for g in e.groups) if e.groups else "all",
        "start": e.start, "end": e.end,
        "start_date": (START + timedelta(days=e.start)).isoformat(), "end_date": (START + timedelta(days=e.end)).isoformat(),
        "shape": e.shape, "ramp_days": e.ramp, "magnitude": round(e.magnitude, 3), "recipe": e.recipe,
        "in_train": e.in_train, "note": e.note,
    } for e in ds.events]).to_csv(ev_path, index=False)


def load_dataset(variant=0, folder=DATA_DIR):
    tel_path, ev_path = _paths(variant, folder)
    tel = pd.read_csv(tel_path)
    data = np.zeros((len(GROUPS), T_TOTAL, 5))
    requests = np.zeros((len(GROUPS), T_TOTAL))
    for g, name in enumerate(GROUPS):
        d = tel[tel["group"] == name].sort_values("window")
        data[g] = d[SIGNALS].to_numpy()
        requests[g] = d["requests"].to_numpy()
    dow = np.array([(START + timedelta(days=t)).weekday() for t in range(T_TOTAL)])
    ev = []
    for r in pd.read_csv(ev_path).itertuples():
        groups = [] if r.groups == "all" else [GROUPS.index(x) for x in r.groups.split(";")]
        ev.append(Event(r.id, r.kind, r.cause, groups, int(r.start), int(r.end), r.shape, int(r.ramp_days),
                        float(r.magnitude), r.recipe, r.note, bool(r.in_train)))
    return _pack(data, requests, ev, dow, variant)


def _data_card(ds):
    tel = pd.read_csv(_paths(0)[0])
    lines = [
        "# Dataset card: LLM service telemetry (450 days x 4 topic groups)", "",
        "One row per day per topic group. Window = one day. Days 0-149 are the healthy training period.", "",
        "## Columns (telemetry.csv)", "",
        "| column | meaning |", "|---|---|",
        "| window, date, weekday | day index, calendar date (day 0 = Monday 2025-01-06), weekday |",
        "| group | billing, login, privacy or shipping |",
        "| requests, load_ratio | questions served that day; requests relative to a typical weekday for the group |",
        "| relevance | how well the retrieved passages matched the questions (0-1, higher is better) |",
        "| length | average answer length in tokens |",
        "| latency | average response time in seconds |",
        "| cost | average cost per answer (arbitrary units, tracks tokens) |",
        "| wording | how far the day's question wording sits from the group's usual wording (context signal) |", "",
        "## Patterns built in", "",
        "- Weekly rhythm: weekends carry roughly half the traffic, and shorter, more casual questions; each group has its own weekday profile.",
        "- Latency follows traffic load, so busy days are slower and quiet days faster.",
        "- Fewer requests means a noisier daily average (weekends, the holiday week).",
        "- Slow annual drift in traffic and relevance, and day-to-day carry-over (autocorrelated noise).",
        "- Cost tracks answer length, so the two move together.",
        "- Natural coupling: when question wording drifts, relevance dips slightly.",
        "- Recurring month-end billing surge (billing traffic x1.6, wording shifts), also present in the training period.",
        "- About 0.4% of readings are one-day logging glitches (large outliers) that are not events.",
        "- Benign events that look alarming but are not faults: traffic surge, one-day maintenance, holiday week, product launch.",
        "- Real failures that start, spread, get fixed, and recover: model swap, stale index, canary rollout, combined fault.",
        "- Overlap: a product launch (login) runs during a stale-index failure (privacy).", "",
        "## Events (events.csv, canonical dataset)", "",
        "| id | kind | cause | groups | days | shape | note |", "|---|---|---|---|---|---|---|",
    ]
    for e in ds.events:
        if e.id.startswith("M") and e.in_train:
            continue
        grp = ", ".join(GROUPS[g] for g in e.groups) if e.groups else "all"
        lines.append(f"| {e.id} | {e.kind} | {e.cause} | {grp} | {e.start}-{e.end} | {e.shape} | {e.note} |")
    lines += ["", "Month-end surges M01.. recur on the last days of every month; those before day 150 sit in the training period.",
              "", f"Variants 1-{N_VARIANTS} (development) and {N_VARIANTS + 1}-{N_VARIANTS + N_HOLDOUT} (held out): the same story "
              "with start dates moved by up to 4 days, sizes scaled 0.7-1.3, and the affected groups reshuffled, each with its own noise. "
              "Variants 11-30 were not looked at while the monitor was being developed.", "",
              f"Rows in telemetry.csv: {len(tel)}"]
    with open(os.path.join(DATA_DIR, "DATASET.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    for v in range(0, N_VARIANTS + N_HOLDOUT + 1):
        save(build(v))
    ds = load_dataset(0)
    _data_card(ds)
    print(f"wrote data/ : canonical + {N_VARIANTS} development variants + {N_HOLDOUT} held-out variants, {len(GROUPS)} groups x {T_TOTAL} days each")
    pd.set_option("display.width", 180)
    print(pd.read_csv(_paths(0)[1]).drop(columns=["start_date", "end_date", "note"]).to_string(index=False))
