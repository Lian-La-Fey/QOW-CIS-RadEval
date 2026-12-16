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

# ------------------------- Settings -------------------------
CORR_PATH = Path(r".\METRIC_BEHAVIOUR_RESULTS\metric_correlations.csv")
MICRO_PATH = Path(r".\METRIC_BEHAVIOUR_RESULTS\micro_metrics.csv")

OUT_DIR = Path(r".\images")

NCS_LABEL = r"NCS$_{\mathrm{pair}}$"
NCS_MICRO_LABEL = "NCS"

OUT_NAME = "dataset_level_scores"
TITLE = r"Evaluator Dataset Levels Scores Compared to Reference"

REF_NAME = "GPT-5.6 Sol (mean)"
REF_COLOR = "black"                         # reference row box (black, dashed)
REF_LS = (0, (4, 2))
FINE_TUNED = ["medgemma-4b-crimson", "GREEN-RadLlama2-7b"]

RANK_LABELS = ["Closest to reference", "2nd closest", "3rd closest"]

# GPT runs to drop from the micro table
DROP_MICRO = ["GPT-5.6 Sol (run 1)", "GPT-5.6 Sol (run 2)", "GPT-5.6 Sol (run 3)"]
MICRO_REF_RAW = "GPT-5.6 Sol (mean of runs)"

# Section -> [(column label, source, category name)]
# source: "corr" -> model_mean/gpt_mean, "micro" -> value
SECTIONS = {
    "ReXVal": [
        ("GREEN", "corr", "ReXVal | all | GREEN"),
        ("CRIMSON", "corr", "ReXVal | all | CRIMSON"),
        (NCS_LABEL, "corr", "ReXVal | all | NCS_pair"),
        (NCS_MICRO_LABEL, "micro", "ReXVal | all | ncs"),
    ],
    "ReXVal (Positive Only)": [
        ("GREEN", "corr", "ReXVal | positive_only | GREEN"),
        ("CRIMSON", "corr", "ReXVal | positive_only | CRIMSON"),
        (NCS_LABEL, "corr", "ReXVal | positive_only | NCS_pair"),
        (NCS_MICRO_LABEL, "micro", "ReXVal | positive_only | ncs"),
    ],
    "MR-RATE": [
        ("GREEN", "corr", "MR-RATE | all | GREEN"),
        ("CRIMSON", "corr", "MR-RATE | all | CRIMSON"),
        (NCS_LABEL, "corr", "MR-RATE | all | NCS_pair"),
        (NCS_MICRO_LABEL, "micro", "MR-RATE | all | ncs"),
    ],
}

# Color scale by column label (GREEN 0..1, all others -1..1)
def scale_for(label):
    return (0.0, 1.0) if label == "GREEN" else (-1.0, 1.0)

FIG_W, FIG_H = 9.25, 5
CELL_FONT = 6.5
TICK_FONT = 5.5
COL_FONT = 5.2
SEC_FONT = 5.2
LEGEND_FONT = 5
TITLE_FONT = 7
LINE_Y = 1.100


# ------------------------- Helpers -------------------------
def fmt(x):
    """0.123 -> .123 ; -0.066 -> -.066"""
    return re.sub(r'^(-?)0\.', r'\1.', f"{x:.2f}")


def clean_name(name):
    name = str(name)
    pattern = re.compile(r'(-it|-Q4|\.Q4|-Instruct|-instruct|_Q4).*', re.IGNORECASE)
    return re.sub(pattern, '', name).replace('.json', '')


# ------------------------- Read data -------------------------
if len(sys.argv) > 1:
    CORR_PATH = Path(sys.argv[1])
    OUT_DIR = CORR_PATH.parent
    MICRO_PATH = CORR_PATH.parent / "micro_metrics.csv"
if len(sys.argv) > 2:
    MICRO_PATH = Path(sys.argv[2])

corr = pd.read_csv(CORR_PATH)
corr["llm"] = corr["llm"].map(clean_name)

micro = pd.read_csv(MICRO_PATH)
micro = micro[~micro["llm"].isin(DROP_MICRO)].copy()
micro["llm"] = micro["llm"].replace({MICRO_REF_RAW: REF_NAME})
micro["llm"] = micro["llm"].map(lambda s: s if s == REF_NAME else clean_name(s))

# All columns: (section, label, source, category)
cols = [(sec, lab, src, cat) for sec, items in SECTIONS.items() for lab, src, cat in items]
col_labels = [c[1] for c in cols]
n_cols = len(cols)

models = sorted(set(corr["llm"]) | (set(micro["llm"]) - {REF_NAME}), key=str.lower)
rows = [REF_NAME] + models                    # reference row on top
val = pd.DataFrame(np.nan, index=rows, columns=range(n_cols))

for j, (sec, lab, src, cat) in enumerate(cols):
    if src == "corr":
        sub = corr[corr["category"] == cat]
        if sub.empty:
            print("WARNING: not found in corr CSV:", cat)
            continue
        ref_val = sub["gpt_mean"].mean()            # identical for every LLM
        val.loc[REF_NAME, j] = ref_val
        for llm, v in sub.groupby("llm")["model_mean"].mean().items():
            if llm in val.index:
                val.loc[llm, j] = v
    else:
        sub = micro[micro["category"] == cat]
        if sub.empty:
            print("WARNING: not found in micro CSV:", cat)
            continue
        for llm, v in sub.groupby("llm")["value"].mean().items():
            if llm in val.index:
                val.loc[llm, j] = v

data = val.values.astype(float)
n_rows = data.shape[0]

# ------------------------- Colors -------------------------
cmap = LinearSegmentedColormap.from_list(
    "div", ["#8c510a", "#e08214", "#fdd9a8", "#ffffff", "#9ecae1", "#2171b5", "#08306b"])

cmap_green = LinearSegmentedColormap.from_list(
    "wg", ["#ffffff", "#d9f0d3", "#a6dba0", "#5aae61", "#1b7837", "#00441b"])

rgba = np.ones((n_rows, n_cols, 4))
for j, lab in enumerate(col_labels):
    vmin, vmax = scale_for(lab)
    cm = cmap_green if lab == "GREEN" else cmap
    for i in range(n_rows):
        v = data[i, j]
        if np.isnan(v):
            rgba[i, j] = (1, 1, 1, 1)
            continue
        t = np.clip((v - vmin) / (vmax - vmin), 0, 1)
        rgba[i, j] = cm(t)

# ------------------------- Plot -------------------------
plt.rcParams.update({"font.size": 6, "font.family": "serif"})
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
ax = fig.add_axes([0.15, 0.12, 0.73, 0.70])
cax_g = fig.add_axes([0.905, 0.12, 0.011, 0.70])
cax_d = fig.add_axes([0.955, 0.12, 0.011, 0.70])
ax.imshow(rgba, aspect="auto")

# Cell text
cell_txt, cell_val = {}, {}
for i in range(n_rows):
    for j in range(n_cols):
        v = data[i, j]
        if np.isnan(v):
            ax.text(j, i, "N/A", ha="center", va="center", fontsize=CELL_FONT, color="gray")
            continue
        vmin, vmax = scale_for(col_labels[j])
        dark = (v - vmin) / (vmax - vmin) > 0.75 or (vmin < 0 and v < -0.5)
        cell_val[(i, j)] = fmt(v)
        cell_txt[(i, j)] = ax.text(j, i, fmt(v), ha="center", va="center", fontsize=CELL_FONT,
                color="white" if dark else "black")

# Separators between sections
start, bounds = 0, []
for sec, items in SECTIONS.items():
    bounds.append((sec, start, start + len(items) - 1))
    start += len(items)
for _, _, end in bounds[:-1]:
    ax.axvline(end + 0.5, color="white", lw=2)

# Reference row box
ref_r = list(val.index).index(REF_NAME)
ax.add_patch(plt.Rectangle((-0.5, ref_r - 0.5), n_cols, 1, fill=False,
                           ec=REF_COLOR, lw=1.2, ls=REF_LS, zorder=5, clip_on=False))

# Fine-tuned model boxes
for ft in FINE_TUNED:
    if ft in val.index:
        r = list(val.index).index(ft)
        ax.add_patch(plt.Rectangle((-0.5, r - 0.5), n_cols, 1, fill=False,
                                   ec="black", lw=1.2, zorder=5, clip_on=False))
    else:
        print(f"WARNING: '{ft}' not found; black box not drawn.")

# Per column: top 3 closest to the reference (underlined) (excluding the reference row)
ranked = []
for j in range(n_cols):
    ref_v = data[ref_r, j]
    if np.isnan(ref_v):
        continue
    cand = [i for i in range(n_rows) if i != ref_r and not np.isnan(data[i, j])]
    cand.sort(key=lambda i: abs(data[i, j] - ref_v))
    for rank, i in enumerate(cand[:3]):
        ranked.append((i, j, rank))
underline_ranks(fig, ax, cell_txt, ranked, cell_val)

# Axes
ax.set_xticks(range(n_cols))
ax.set_xticklabels(col_labels, fontsize=COL_FONT, rotation=0, ha="center", va="bottom")
ax.set_yticks(range(n_rows)); ax.set_yticklabels(val.index, fontsize=TICK_FONT)
ax.xaxis.tick_top()
ax.tick_params(axis="x", length=0, pad=1.5)
ax.tick_params(axis="y", length=0)
for s in ax.spines.values():
    s.set_visible(False)

# Section line + heading
for sec, s, e in bounds:
    ax.plot([s - 0.4, e + 0.4], [LINE_Y, LINE_Y], color="black", lw=0.6,
            transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text((s + e) / 2, LINE_Y + 0.012, sec, transform=ax.get_xaxis_transform(),
            fontsize=SEC_FONT, fontstyle="italic", ha="center", va="bottom")

# Colorbars: GREEN (0..1) and CRIMSON / NCS_pair / NCS (-1..1)
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
cb_g = fig.colorbar(ScalarMappable(Normalize(0, 1), cmap_green), cax=cax_g)
cb_g.ax.set_title("GREEN", fontsize=5.5, pad=4)
cb_g.set_ticks([0, 0.5, 1])
cb_d = fig.colorbar(ScalarMappable(Normalize(-1, 1), cmap), cax=cax_d)
cb_d.ax.set_title(f"CRIMSON\n{NCS_LABEL}\nNCS", fontsize=5.5, pad=4, linespacing=1.2)
cb_d.set_ticks(np.arange(-1, 1.01, 0.5))
for cb in (cb_g, cb_d):
    cb.ax.tick_params(labelsize=5, length=2, width=0.4)
    cb.outline.set_linewidth(0.3)

# Legend
handles = rank_legend_handles(RANK_LABELS)
handles.append(Patch(fill=False, ec=REF_COLOR, lw=1.2, ls=REF_LS, label="Reference"))
handles.append(Patch(fill=False, ec="black", lw=1.2, label="Fine-tuned"))
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
          ncol=5, frameon=False, fontsize=LEGEND_FONT, handlelength=2.0,
          handletextpad=0.4, columnspacing=1.5, borderaxespad=0.2)

# fig.suptitle(TITLE, fontsize=TITLE_FONT, fontweight="bold", y=0.995)

OUT_DIR.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    out = OUT_DIR / f"{OUT_NAME}.{ext}"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("Saved:", out)
plt.close(fig)
