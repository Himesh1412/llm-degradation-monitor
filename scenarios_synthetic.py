"""Controlled synthetic scenarios (stage 1): one clean failure per run, known size.

Used for sensitivity testing. The realistic multi-event dataset lives in make_data.py.

Synthetic telemetry for the LLM-degradation monitor.

One run = 4 topic groups x T windows x 5 signals, plus a truth log that says
what was injected, where and when. The first N_NORMAL windows are always
healthy (used to learn "normal"); windows N_NORMAL..ONSET-1 stay clean as a
false-alarm check; the injection starts at ONSET.
"""
from dataclasses import dataclass
import numpy as np

GROUPS = ["billing", "login", "privacy", "shipping"]
SIGNALS = ["relevance", "length", "latency", "cost", "wording"]
REL, LEN, LAT, COST, WORD = range(5)
RESPONSE = [REL, LEN, LAT, COST]      # columns the anomaly model sees; WORD is context only

T_TOTAL = 260
N_NORMAL = 150
ONSET = 180

SCENARIOS = ["none", "input", "model", "retrieval", "both", "gradual"]
SIZES = ["small", "medium", "large"]
MODEL_SHIFT = {"small": 0.10, "medium": 0.20, "large": 0.40}      # relative change in length/cost/latency
RETRIEVAL_DROP = {"small": 0.05, "medium": 0.10, "large": 0.20}   # drop in relevance
WORDING_SHIFT = {"small": 0.08, "medium": 0.16, "large": 0.32}    # rise in question-wording drift
WORDING_TO_RELEVANCE = 0.25    # natural coupling: wording drift slightly lowers relevance
MODEL_RECIPES = ["verbose", "terse", "slow", "mismatch"]

_BASE = {
    "billing":  dict(rel=0.80, length=220, lat=1.6),
    "login":    dict(rel=0.85, length=150, lat=1.2),
    "privacy":  dict(rel=0.74, length=260, lat=2.0),
    "shipping": dict(rel=0.82, length=180, lat=1.4),
}


@dataclass
class Run:
    data: np.ndarray       # (groups, windows, signals)
    scenario: str
    size: str
    seed: int
    causes: set            # subset of {"model", "retrieval", "input"}
    groups: list           # affected group indices ([] when global or none)
    recipe: str


def _ar1(rng, n, phi):
    e = rng.standard_normal(n)
    x = np.zeros(n)
    x[0] = e[0]
    s = np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + s * e[t]
    return x


def _group_series(rng, p, T):
    load = _ar1(rng, T, 0.6)                       # shared "busy-ness": drives length and latency
    length = p["length"] * (1 + 0.08 * load + 0.03 * rng.standard_normal(T))
    latency = p["lat"] * (1 + 0.10 * load + 0.04 * rng.standard_normal(T))
    cost = 0.012 * length * (1 + 0.02 * rng.standard_normal(T))      # cost tracks length
    wording = 0.30 + 0.04 * _ar1(rng, T, 0.8)                         # harmless natural wander
    relevance = p["rel"] + 0.03 * rng.standard_normal(T) - WORDING_TO_RELEVANCE * (wording - 0.30)
    out = np.stack([relevance, length, latency, cost, wording], axis=1)
    spikes = rng.random(out.shape) < 0.01                             # occasional one-off outliers
    out = out + spikes * rng.choice([-1.0, 1.0], size=out.shape) * 4 * out.std(axis=0)
    return out


def _ramp(T, onset, gradual):
    r = np.zeros(T)
    if gradual:
        r[onset:] = np.arange(1, T - onset + 1) / (T - onset)
    else:
        r[onset:] = 1.0
    return r


def _apply_model(data, recipe, m, r):
    f = (1 + m * r)
    if recipe == "verbose":
        data[:, :, LEN] *= f
        data[:, :, COST] *= f
        data[:, :, LAT] *= (1 + 0.6 * m * r)
    elif recipe == "terse":
        data[:, :, LEN] *= (1 - m * r)
        data[:, :, COST] *= (1 - m * r)
        data[:, :, LAT] *= (1 - 0.5 * m * r)
    elif recipe == "slow":
        data[:, :, LAT] *= (1 + 1.5 * m * r)
    elif recipe == "mismatch":                  # longer answers but cost does not follow
        data[:, :, LEN] *= f


def generate(scenario, size, seed):
    """Same seed -> same healthy baseline across scenarios (paired comparison)."""
    G = len(GROUPS)
    rng = np.random.default_rng(seed)
    data = np.stack([_group_series(rng, _BASE[g], T_TOTAL) for g in GROUPS])

    pick = np.random.default_rng(seed + 10_000)
    g = int(pick.integers(G))
    recipe = str(pick.choice(MODEL_RECIPES))
    causes, groups, used_recipe = set(), [], "-"

    if scenario in ("model", "both", "gradual"):
        _apply_model(data, recipe, MODEL_SHIFT[size], _ramp(T_TOTAL, ONSET, scenario == "gradual"))
        causes.add("model")
        used_recipe = recipe
    if scenario in ("retrieval", "both"):
        data[g, :, REL] -= RETRIEVAL_DROP[size] * _ramp(T_TOTAL, ONSET, False)
        causes.add("retrieval")
        groups = [g]
    if scenario == "input":
        r = _ramp(T_TOTAL, ONSET, False)
        data[g, :, WORD] += WORDING_SHIFT[size] * r
        data[g, :, REL] -= WORDING_TO_RELEVANCE * WORDING_SHIFT[size] * r
        causes.add("input")
        groups = [g]

    data[:, :, REL] = np.clip(data[:, :, REL], 0, 1)
    data[:, :, WORD] = np.clip(data[:, :, WORD], 0, None)
    return Run(data, scenario, size if scenario != "none" else "-", seed, causes, groups, used_recipe)


if __name__ == "__main__":
    import os
    import pandas as pd
    run = generate("both", "large", 0)
    rows = []
    for gi, name in enumerate(GROUPS):
        df = pd.DataFrame(run.data[gi], columns=SIGNALS)
        df.insert(0, "window", range(T_TOTAL))
        df.insert(0, "group", name)
        rows.append(df)
    os.makedirs("outputs", exist_ok=True)
    pd.concat(rows).to_csv("outputs/sample_run.csv", index=False)
    print("truth:", run.causes, "groups:", [GROUPS[i] for i in run.groups], "recipe:", run.recipe)
    print("wrote outputs/sample_run.csv")
