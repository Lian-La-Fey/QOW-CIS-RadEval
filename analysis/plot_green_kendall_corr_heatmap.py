import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from rank_marks import underline_ranks, rank_legend_handles
from matplotlib.transforms import ScaledTranslation

# ------------------------- Settings -------------------------
BASE = Path(".")
PANELS = [
    dict(
        csv=BASE / r"GREEN_CORR_RESULTS\green_rexval_radiologist_llm_correlation_results.csv",
        header="ReXVal (Radiologist)",
        cats=["Total Significant", "Total Insignificant", "Total Errors"],
    ),
    dict(
        csv=BASE / r"GREEN_CORR_RESULTS\green_rexval_gpt_llm_correlation_results.csv",
        header="ReXVal (GPT 5.6 Sol Mean)",
        cats=["Total Significant", "Total Insignificant", "Total Errors", "Matched Findings"],
    ),
    dict(
        csv=BASE / r"GREEN_CORR_RESULTS\green_mrrate_gpt_llm_correlation_results.csv",
        header="MR-RATE (GPT 5.6 Sol Mean)",
        cats=["Total Significant", "Total Insignificant", "Total Errors", "Matched Findings"],
    ),
]

# Column labels (CSV category name -> axis label)
LABELS = {
    "Total Significant":   "Total\nSignif.\nError",
    "Total Insignificant": "Total\nInsignif.\nError",
    "Total Errors":        "Total\nError",
    "Matched Findings":    "Matched\nFindings",
}

ROLE = "candidate"                 # None = no filter
OUT_DIR = Path("./images")
OUT_PREFIX = "Fig4"
FINE_TUNED = "GREEN-RadLlama2-7b"
P_THRESHOLD = 0.001                # p >= this value -> † mark
SIG_MARK = r"$^{\dagger}$"

FIG_W, FIG_H = 7.2, 5.3
FONT_SCALE = 1.9
BASE_FONT = 6 * FONT_SCALE
CELL_FONT = 5 * FONT_SCALE
TICK_FONT = 5.5 * FONT_SCALE * 0.8
HEADER_FONT = 5.75 * FONT_SCALE * 0.8
LEGEND_FONT = 5.5 * FONT_SCALE * 0.9
CBAR_FONT = 5.5 * FONT_SCALE * 0.8
TITLE_FONT = 7.5 * FONT_SCALE * 0.9
HDR_LINE_OFFSET_PT = 40            # gap between column labels and header line (pt)
TITLE = ""                                                 # no in-figure title (journal guideline)

RANK_LABELS = ["Best in column", "2nd best", "3rd best"]
VCOL, PCOL = "kendall_tau", "kendall_p"


def fmt(x):
    """0.123 -> .123 ; -0.066 -> -.066"""
    return f"{x:.2f}"


def clean_name(name):
    name = str(name)
    pattern = re.compile(r'(-it|-Q4|\.Q4|-Instruct|-instruct|_Q4).*', re.IGNORECASE)
    return re.sub(pattern, '', name).replace('.json', '')


def load_pivots(csv_path, cats):
    df = pd.read_csv(csv_path)
    if ROLE is not None and "role" in df.columns:
        df = df[df["role"] == ROLE]
    df = df.copy()
    df["llm"] = df["llm"].map(clean_name)
    sub = df[df["category"].isin(cats)]
    out = []
    for col in (VCOL, PCOL):
        p = sub.pivot_table(index="llm", columns="category", values=col, aggfunc="mean")
        p = p.reindex(columns=cats)
        out.append(p)
    return out  # val, pv


# ------------------------- Read data -------------------------
# Optionally, the CSV paths can also be passed on the command line (3 of them)
if len(sys.argv) > 3:
    for k in range(3):
        PANELS[k]["csv"] = Path(sys.argv[k + 1])

loaded = [load_pivots(p["csv"], p["cats"]) for p in PANELS]

# Shared row order across all panels (union of models, sorted by name)
all_models = sorted(set().union(*[set(l[0].index) for l in loaded]), key=str.lower)
loaded = [[t.reindex(all_models) for t in l] for l in loaded]
n_rows = len(all_models)

cmap = LinearSegmentedColormap.from_list(
    "div", ["#8c510a", "#e08214", "#fdd9a8", "#ffffff", "#9ecae1", "#2171b5", "#08306b"])

# ------------------------- Plot -------------------------
plt.rcParams.update({"font.size": BASE_FONT, "font.family": "serif"})
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)

n_cols_list = [len(p["cats"]) for p in PANELS]
gs = fig.add_gridspec(
    1, len(PANELS) + 1,
    width_ratios=n_cols_list + [0.12],
    left=0.14, right=0.965, top=0.76 if TITLE else 0.80, bottom=0.10,
    wspace=0.06,
)
axes = [fig.add_subplot(gs[0, k]) for k in range(len(PANELS))]
cax = fig.add_subplot(gs[0, -1])

im = None
for k, (ax, P, (val, pv)) in enumerate(zip(axes, PANELS, loaded)):
    cats = P["cats"]
    data = val.values
    n_cols = data.shape[1]
    im = ax.imshow(data, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

    # Cell text: tau†
    cell_txt, cell_val = {}, {}
    for i in range(n_rows):
        for j in range(n_cols):
            v = data[i, j]
            if np.isnan(v):
                ax.text(j, i, "N/A", ha="center", va="center",
                        fontsize=CELL_FONT, color="gray")
                continue
            mark = SIG_MARK if (not np.isnan(pv.iat[i, j]) and pv.iat[i, j] >= P_THRESHOLD) else ""
            cell_val[(i, j)] = fmt(v)
            cell_txt[(i, j)] = ax.text(j, i, f"{fmt(v)}{mark}", ha="center", va="center", fontsize=CELL_FONT,
                    color="white" if abs(v) > 0.5 else "black")

    # Box around the fine-tuned model
    if FINE_TUNED in all_models:
        r = all_models.index(FINE_TUNED)
        ax.add_patch(plt.Rectangle((-0.5, r - 0.5), n_cols, 1, fill=False,
                                   ec="black", lw=1.2, zorder=5, clip_on=False))
    elif k == 0:
        print(f"WARNING: '{FINE_TUNED}' not found; black box not drawn.")

    # Top 3 per column: underline the value (solid / dashed / dotted)
    ranked = []
    for j in range(n_cols):
        col = data[:, j]
        valid = np.where(~np.isnan(col))[0]
        if valid.size == 0:
            continue
        top = valid[np.argsort(-col[valid], kind="stable")][:3]
        for rank, i in enumerate(top):
            ranked.append((i, j, rank))
    underline_ranks(fig, ax, cell_txt, ranked, cell_val)

    # Axes
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([LABELS[c] for c in cats], fontsize=TICK_FONT,
                       ha="center", va="bottom", linespacing=1.1)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_yticks(range(n_rows))
    if k == 0:
        ax.set_yticklabels(all_models, fontsize=TICK_FONT)
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    # Panel header: line + text above the columns
    off = ScaledTranslation(0, HDR_LINE_OFFSET_PT / 72, fig.dpi_scale_trans)
    ax.plot([0.02, 0.98], [1, 1], transform=ax.transAxes + off,
            color="black", lw=0.8, clip_on=False, solid_capstyle="butt")
    ax.text(0.5, 1, P["header"], transform=ax.transAxes + off + ScaledTranslation(0, 2 / 72, fig.dpi_scale_trans),
            ha="center", va="bottom", fontsize=HEADER_FONT, fontweight="bold")

# Single shared colorbar (far right)
cb = fig.colorbar(im, cax=cax)
cb.set_label(r"Kendall $\tau$", fontsize=CBAR_FONT)
cb.set_ticks(np.arange(-1, 1.01, 0.5))
cb.ax.tick_params(labelsize=CBAR_FONT - 0.5, length=2, width=0.4)
cb.outline.set_linewidth(0.3)

# Shared legend (below the figure)
handles = rank_legend_handles(RANK_LABELS)
handles.append(Patch(fill=False, ec="black", lw=1.2, label="Fine-tuned"))
handles.append(Patch(fill=False, ec="none", label=f"$\\dagger$: $p \\geq {P_THRESHOLD}$"))
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0),
           ncol=5, frameon=False, fontsize=LEGEND_FONT, handlelength=2.0,
           handletextpad=0.4, columnspacing=1.2)

# if TITLE:
#     fig.suptitle(TITLE, fontsize=TITLE_FONT, fontweight="bold", y=0.995)

OUT_DIR.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    out = OUT_DIR / f"{OUT_PREFIX}.{ext}"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("Saved:", out)
plt.close(fig)
