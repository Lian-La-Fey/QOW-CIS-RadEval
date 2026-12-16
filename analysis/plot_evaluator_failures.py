import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

CSV_PATH = r".\METRIC_BEHAVIOUR_RESULTS\parse_failures.csv"

# Evaluators to exclude from the plot
EXCLUDE_PREFIX = "gpt_run_"
# Special (fine-tuned) models shown separately at the top
SPECIAL = ["GREEN-RadLlama2-7b", "medgemma-4b-crimson"]

df = pd.read_csv(CSV_PATH)
df = df[~df["evaluator"].str.startswith(EXCLUDE_PREFIX)]

# (evaluator) x (framework, benchmark) table; missing combinations are 0
pivot = (
    df.pivot_table(index="evaluator", columns=["framework", "benchmark"],
                   values="n_parse_failed", aggfunc="sum", fill_value=0)
)
cols = [("green", "ReXVal"), ("green", "MR-RATE"),
        ("crimson", "ReXVal"), ("crimson", "MR-RATE")]
pivot = pivot.reindex(columns=cols, fill_value=0)
pivot["total"] = pivot.sum(axis=1)

# Ordering: special models on top, others by total (ascending) and name
special = [m for m in SPECIAL if m in pivot.index]
others = pivot.drop(index=special).sort_values(
    ["total", "evaluator"] if pivot.index.name == "evaluator" else "total",
    kind="stable")
ordered = pd.concat([pivot.loc[special], others])

names = ordered.index.tolist()
vals = ordered[cols].to_numpy(dtype=float)
totals = ordered["total"].astype(int).tolist()
n_special = len(special)

gap = 0.6
y = np.arange(len(names), dtype=float)
y[n_special:] += gap

# Two panels, one per method, so the method is named by the panel title and
# never has to be read from colour (colour-blind safe). Inside a panel the
# benchmark is told apart by lightness: dark = ReXVal, light = MR-RATE.
PANELS = [
    ("GREEN",   [("green", "ReXVal"), ("green", "MR-RATE")],     ["#1b7837", "#a6dba0"]),
    ("CRIMSON", [("crimson", "ReXVal"), ("crimson", "MR-RATE")], ["#b2182b", "#f4a582"]),
]
BENCH_LABELS = ["ReXVal", "MR-RATE"]

plt.rcParams.update({"font.size": 6, "font.family": "serif"})
fig, axes = plt.subplots(1, 2, figsize=(3.3, 3.3), dpi=300, sharey=True,
                         gridspec_kw={"width_ratios": [3, 1], "wspace": 0.08})

for ax, (title, pcols, pcolors) in zip(axes, PANELS):
    pv = ordered[pcols].to_numpy(dtype=float)
    ptot = pv.sum(axis=1).astype(int)

    left = np.zeros(len(names))
    for k in range(2):
        ax.barh(y, pv[:, k], left=left, height=0.75, color=pcolors[k],
                edgecolor="white", linewidth=0.3)
        left += pv[:, k]

    xmax = max(int(ptot.max()), 1)
    for yi, t in zip(y, ptot):
        if t > 0:                                    # zero bars stay unlabelled
            ax.text(t + xmax * 0.02, yi, str(t), va="center", ha="left", fontsize=5.5)

    if 0 < n_special < len(names):
        sep_y = (y[n_special - 1] + y[n_special]) / 2
        ax.axhline(sep_y, color="black", linewidth=0.6, linestyle="--")

    ax.set_title(title, fontsize=6.5, fontweight="bold", pad=3)   # panel label, not a figure title
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=4 if title == "CRIMSON" else 8))
    ax.set_xlim(0, xmax * 1.18 + 1)
    ax.xaxis.grid(True, linewidth=0.3, alpha=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="both", length=2, width=0.4)

axes[0].set_yticks(y)
axes[0].set_yticklabels(names)
axes[0].invert_yaxis()
axes[1].tick_params(axis="y", length=0)
fig.supxlabel("Unparsable responses", fontsize=6, y=0.02)

# One legend for both panels: each entry shows the GREEN and the CRIMSON shade
handles = [(Patch(color=PANELS[0][2][k]), Patch(color=PANELS[1][2][k])) for k in range(2)]
axes[0].legend(handles, BENCH_LABELS, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
               loc="upper right", bbox_to_anchor=(1.0, 0.86), frameon=False, fontsize=5.5, handlelength=2.0,
               handletextpad=0.5, borderaxespad=0.3)

fig.savefig("./images/Fig3.pdf", bbox_inches="tight")
fig.savefig("./images/Fig3.png", bbox_inches="tight", dpi=300)