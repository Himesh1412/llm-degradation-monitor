"""Build the report figures from real program output and result files.

    python make_figures.py        # writes outputs/figures/*.png

Console images are rendered from the saved text in outputs/captured/ (the program's actual stdout,
plain monospace, nothing edited). Charts are drawn from the dataset and the result CSVs.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from make_data import GROUPS, N_NORMAL, T_TOTAL, load_dataset, REL, LEN, LAT, COST, WORD

OUT = "outputs/figures"
CAP = "outputs/captured"
BG, FG, BAR = "#1e1e1e", "#d4d4d4", "#2d2d2d"


def console(text_file, command, out_name, first=None, last=None, drop_blank_edges=True):
    """Render saved console text as an image that looks like a terminal window."""
    lines = open(os.path.join(CAP, text_file), encoding="utf-8").read().rstrip("\n").split("\n")
    if first is not None or last is not None:
        lines = lines[first:last]
    while drop_blank_edges and lines and not lines[0].strip():
        lines.pop(0)
    cols = max(len(l) for l in lines)
    font = 9
    cw, lh = 0.602 * font / 72, 1.45 * font / 72                  # character width and line height in inches
    w, h = cols * cw + 0.7, len(lines) * lh + 0.95
    fig = plt.figure(figsize=(w, h), dpi=200, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, h - 0.38), w, 0.38, color=BAR))
    for i, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
        ax.add_patch(plt.Circle((0.22 + i * 0.22, h - 0.19), 0.06, color=c))
    ax.text(w / 2, h - 0.19, "ml project  -  " + command, ha="center", va="center", color="#9a9a9a", fontsize=8, family="monospace")
    ax.text(0.35, h - 0.62, "$ " + command, ha="left", va="center", color="#6a9955", fontsize=font, family="monospace")
    for i, line in enumerate(lines):
        ax.text(0.35, h - 0.62 - (i + 1) * lh, line, ha="left", va="center", color=FG, fontsize=font, family="monospace")
    fig.savefig(os.path.join(OUT, out_name), facecolor=BG)
    plt.close(fig)


def dataset_overview():
    ds = load_dataset(0)
    g = 2                                                          # privacy: shows the stale-index failure best
    names = ["requests", "relevance", "length", "latency", "cost", "wording"]
    series = [ds.requests[g]] + [ds.data[g][:, i] for i in (REL, LEN, LAT, COST, WORD)]
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 5.6), sharex=True)
    for ax, name, y in zip(axes, names, series):
        for e in ds.events:
            if e.in_train or not (not e.groups or g in e.groups or "model" in e.cause):
                continue
            ax.axvspan(e.start, e.end + 1, color="#d9534f" if e.kind == "failure" else "#8fa8c8", alpha=0.25, lw=0)
        ax.plot(range(T_TOTAL), y, lw=0.9, color="#1f4e8c")
        ax.axvline(N_NORMAL, color="black", lw=1)
        ax.set_ylabel(name, fontsize=9)
        ax.tick_params(labelsize=8)
    for e in ds.events:
        if e.in_train or not (not e.groups or g in e.groups or "model" in e.cause):
            continue
        axes[0].text((e.start + e.end) / 2 + 0.5, 1.02, e.id, transform=axes[0].get_xaxis_transform(), ha="center", va="bottom",
                     fontsize=8, color="#7a1f1f" if e.kind == "failure" else "#2c4a73")
    axes[0].text(N_NORMAL - 3, 1.02, "training | test", transform=axes[0].get_xaxis_transform(), ha="right", va="bottom", fontsize=8)
    axes[-1].set_xlabel("day")
    fig.suptitle("Privacy group, 450 days. Red = real faults, blue = harmless events, black line = end of training",
                 fontsize=10, y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_dataset_overview.png"), dpi=140)
    plt.close(fig)


def dataset_patterns():
    ds = load_dataset(0)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    days = np.arange(T_TOTAL)
    dow = np.array([d % 7 for d in days])
    tr = days < N_NORMAL
    wd = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for gi, name in enumerate(GROUPS):
        ratio = ds.ctx[gi][:, -1]
        ax[0].plot(wd, [ratio[tr & (dow == d)].mean() for d in range(7)], marker="o", label=name)
    ax[0].set_title("Traffic by weekday (training days)", fontsize=10)
    ax[0].set_ylabel("requests / typical weekday")
    ax[0].legend(fontsize=8)
    gi = 0
    ax[1].scatter(ds.ctx[gi][tr, -1], ds.data[gi][tr, LAT], s=14, alpha=0.7)
    ax[1].set_title("Billing: latency rises with traffic load", fontsize=10)
    ax[1].set_xlabel("load ratio")
    ax[1].set_ylabel("latency (s)")
    ax[2].scatter(ds.data[gi][tr, LEN], ds.data[gi][tr, COST], s=14, alpha=0.7, color="#2e8b57")
    ax[2].set_title("Billing: cost follows answer length", fontsize=10)
    ax[2].set_xlabel("length (tokens)")
    ax[2].set_ylabel("cost")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_dataset_patterns.png"), dpi=140)
    plt.close(fig)


def sensitivity():
    df = pd.read_csv("outputs/results_pca_summary.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for scn, label in (("model", "model drift"), ("retrieval", "retrieval drift"), ("both", "both together"), ("gradual", "slow gradual drift")):
        d = df[df["scenario"] == scn].set_index("size").loc[["small", "medium", "large"]]
        ax.plot(["small", "medium", "large"], d["detect%"], marker="o", label=label)
    ax.set_ylim(0, 105)
    ax.set_ylabel("failures caught (%)")
    ax.set_xlabel("failure size")
    ax.set_title("Controlled scenarios: detection by failure size (20 seeds)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_sensitivity.png"), dpi=140)
    plt.close(fig)


def method_comparison():
    df = pd.read_csv("outputs/dataset_method_comparison_holdout_peer.csv")
    short = ["PCA only", "Autoencoder\nonly", "PCA or AE\nfires", "PCA and AE\nagree"]
    x = np.arange(len(df))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.6, 1]})
    ax[0].bar(x - 0.2, df["F2 caught%"], 0.4, label="stale index caught", color="#1f4e8c")
    ax[0].bar(x + 0.2, df["F2 cause%"], 0.4, label="cause named correctly", color="#8fa8c8")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(short, fontsize=9)
    ax[0].set_ylim(0, 100)
    ax[0].set_ylabel("share of 20 held-out datasets (%)")
    ax[0].set_title("Slow stale-index failure (F2)", fontsize=10)
    ax[0].legend(fontsize=8)
    for i, v in enumerate(df["F2 caught%"]):
        ax[0].text(i - 0.2, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
    for i, v in enumerate(df["F2 cause%"]):
        ax[0].text(i + 0.2, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
    ax[1].bar(x, df["false alarms/100d"], 0.55, color="#d9534f")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(short, fontsize=8)
    ax[1].set_ylabel("false alarms per 100 quiet days")
    ax[1].set_title("False alarms (lower is better)", fontsize=10)
    for i, v in enumerate(df["false alarms/100d"]):
        ax[1].text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax[1].set_ylim(0, df["false alarms/100d"].max() * 1.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_method_comparison.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    console("01_make_data.txt", "python make_data.py", "console_01_make_data.png")
    console("02_controlled_scenarios.txt", "python evaluate.py", "console_02_controlled.png", last=19)
    console("03_explain_model_large.txt", "python evaluate.py --explain model large 3", "console_03_explain_model.png",
            first=None, last=None)
    console("04_explain_retrieval_large.txt", "python evaluate.py --explain retrieval large 3", "console_04_explain_retrieval.png")
    console("05_dataset_canonical.txt", "python evaluate_dataset.py --variants 0 --plot", "console_05_canonical.png")
    lines = open(os.path.join(CAP, "06_holdout_comparison.txt"), encoding="utf-8").read().split("\n")
    i_fa = next(i for i, l in enumerate(lines) if l.startswith("FALSE ALARMS"))
    open(os.path.join(CAP, "06a_failures.txt"), "w", encoding="utf-8").write("\n".join(lines[:i_fa]))
    open(os.path.join(CAP, "06b_false_alarms.txt"), "w", encoding="utf-8").write("\n".join(lines[i_fa:]))
    console("06a_failures.txt", "python evaluate_dataset.py --holdout --methods pca,ae,either,both --peer", "console_06a_failures.png")
    console("06b_false_alarms.txt", "(same command, second table)", "console_06b_false_alarms.png")
    dataset_overview()
    dataset_patterns()
    sensitivity()
    method_comparison()
    print("figures:", sorted(os.listdir(OUT)))
