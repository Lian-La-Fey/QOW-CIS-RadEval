import re
import sys

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch

# ------------------------- Settings -------------------------
CSV_PATH = Path(r".\THROUGHPUT_VRAM_RESULTS\llm_throughput_vram.csv")

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "images"
print(f"SCRIPT_DIR: {SCRIPT_DIR}\nOUT_DIR: {OUT_DIR}")

OUT_NAME = "Fig7"
TITLE = "Evaluator Throughput and VRAM Usage"

# Fine-tuned models
FINE_TUNED_PREFIXES = ["GREEN-RadLlama2-7b", "medgemma-4b-crimson"]

# Section -> {CSV category name: table column label}
SECTIONS = {
    "Kaggle (2\u00d7T4, 15 GB)": {
        "kaggle: overall_throughput_tok_s": "Throughput\n(tok/s)",
        "kaggle: vram_mean_mb": "VRAM\n(GB)",
    },
    "Colab (A100, 40 GB)": {
        "colab: overall_throughput_tok_s": "Throughput\n(tok/s)",
        "colab: vram_mean_mb": "VRAM\n(GB)",
    },
}

cmap_thr = LinearSegmentedColormap.from_list("thr", ["#ffffff", "#a1d99b", "#31a354"])
cmap_vram = LinearSegmentedColormap.from_list("vram", ["#ffffff", "#fdd0a2", "#e6550d"])
METRIC_CMAP = {
    "overall_throughput_tok_s": cmap_thr,
    "vram_mean_mb": cmap_vram,
}
METRIC_FMT = {
    "overall_throughput_tok_s": lambda x: f"{x:.1f}",
    "vram_mean_mb": lambda x: f"{x / 1000:.1f}",        # MB -> GB, as in the text
}

# True: Kaggle and Colab share the same color scale for the same metric
SHARED_SCALE_PER_METRIC = True

# Drawn at its final printed size (one column of the two-column layout, ~84 mm),
# so the font sizes below are the sizes on the page. Include it in LaTeX with
# width=\linewidth (no further scaling).
FIG_W = 3.30            # figure width [in]
ROW_H = 0.128           # height of one table row [in]
M_LEFT = 1.20           # left margin (model names) [in]
M_RIGHT = 0.02          # right margin [in]
M_TOP = 0.50            # top margin (section + column labels) [in]
M_BOTTOM = 0.24         # bottom margin (legend) [in]
SEC_LINE_OFF = 0.25     # height of the section line above the table [in]

CELL_FONT = 7
TICK_FONT = 7
COL_FONT = 6.5
SEC_FONT = 6.5
LEGEND_FONT = 6.5
TITLE_FONT = 5.5

# ------------------------- Helpers -------------------------
CSV_CATS = [c for sec in SECTIONS.values() for c in sec]
COL_LABELS = [l for sec in SECTIONS.values() for l in sec.values()]
COL_METRICS = [c.split(": ", 1)[1] for c in CSV_CATS]

DISPLAY_NAMES = {
    "medgemma-4b-it-crimson-Q4_K_M": "medgemma-4b-crimson",
    "medgemma-4b-it-crimson-BF16": "medgemma-4b-crimson-BF16",
}

def clean_name(name):
    name = str(name).replace('.json', '')
    if name in DISPLAY_NAMES:
        return DISPLAY_NAMES[name]
    pattern = re.compile(r'(-it|-Q4|\.Q4|-Instruct|-instruct|_Q4).*', re.IGNORECASE)
    return re.sub(pattern, '', name)


def is_fine_tuned(name):
    return any(name.lower().startswith(p.lower()) for p in FINE_TUNED_PREFIXES)


# ------------------------- Read data -------------------------
if len(sys.argv) > 1:
    CSV_PATH = Path(sys.argv[1])
    OUT_DIR = CSV_PATH.parent

df = pd.read_csv(CSV_PATH)
df["llm"] = df["llm"].map(clean_name)
df["value"] = pd.to_numeric(df["value"], errors="coerce")

missing = [c for c in CSV_CATS if c not in set(df["category"])]
if missing:
    print("WARNING: Categories not found in the CSV:", missing)

val = df[df["category"].isin(CSV_CATS)].pivot_table(
    index="llm", columns="category", values="value", aggfunc="mean")
val = val.reindex(columns=CSV_CATS)
val.columns = COL_LABELS
val = val.loc[sorted(val.index, key=str.lower)]

data = val.values.astype(float)
n_rows, n_cols = data.shape

# ------------------------- Normalization -------------------------
norms = []
for j in range(n_cols):
    if SHARED_SCALE_PER_METRIC:
        idx = [k for k, m in enumerate(COL_METRICS) if m == COL_METRICS[j]]
        block = data[:, idx]
    else:
        block = data[:, [j]]
    vmax = np.nanmax(block) if not np.all(np.isnan(block)) else 1.0
    norms.append(Normalize(vmin=0, vmax=vmax))

rgba = np.ones((n_rows, n_cols, 4))
for j in range(n_cols):
    cm = METRIC_CMAP[COL_METRICS[j]]
    for i in range(n_rows):
        v = data[i, j]
        rgba[i, j] = (1, 1, 1, 1) if np.isnan(v) else cm(norms[j](v))

# ------------------------- Plot -------------------------
plt.rcParams.update({"font.size": 6, "font.family": "serif"})
ax_w_in = FIG_W - M_LEFT - M_RIGHT
ax_h_in = ROW_H * n_rows                  # height grows with the number of models
FIG_H = M_TOP + ax_h_in + M_BOTTOM
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
ax = fig.add_axes([M_LEFT / FIG_W, M_BOTTOM / FIG_H,
                   ax_w_in / FIG_W, ax_h_in / FIG_H])
ax.imshow(rgba, aspect="auto")

# Cell text
for i in range(n_rows):
    for j in range(n_cols):
        v = data[i, j]
        if np.isnan(v):
            ax.text(j, i, "N/A", ha="center", va="center", fontsize=CELL_FONT, color="gray")
            continue
        color = "white" if norms[j](v) > 0.75 else "black"
        ax.text(j, i, METRIC_FMT[COL_METRICS[j]](v), ha="center", va="center",
                fontsize=CELL_FONT, color=color)

# Cell grid
ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
ax.grid(which="minor", color="white", lw=0.5)
ax.tick_params(which="minor", length=0)

# Separator between sections
start = 0
bounds = []
for sec, cols in SECTIONS.items():
    bounds.append((sec, start, start + len(cols) - 1))
    start += len(cols)
for _, _, end in bounds[:-1]:
    ax.axvline(end + 0.5, color="black", lw=0.6)

# Black box around fine-tuned models
found_ft = False
for r, name in enumerate(val.index):
    if is_fine_tuned(name):
        found_ft = True
        ax.add_patch(plt.Rectangle((-0.5, r - 0.5), n_cols, 1, fill=False,
                                   ec="black", lw=1.0, zorder=5, clip_on=False))
if not found_ft:
    print("WARNING: No fine-tuned model found; black box not drawn.")

# Axes
ax.set_xticks(range(n_cols))
ax.set_xticklabels(COL_LABELS, fontsize=COL_FONT, rotation=0, ha="center", va="bottom",
                   linespacing=1.0)
ax.set_yticks(range(n_rows))
ax.set_yticklabels(val.index, fontsize=TICK_FONT)
ax.xaxis.tick_top()
ax.tick_params(axis="x", which="major", length=0, pad=1.0)
ax.tick_params(axis="y", which="major", length=0, pad=1.5)
for s in ax.spines.values():
    s.set_visible(False)

# Section line + heading (fixed inch offset: independent of the number of rows)
line_y = 1 + SEC_LINE_OFF / ax_h_in
text_y = line_y + 0.03 / ax_h_in
for sec, s, e in bounds:
    ax.plot([s - 0.4, e + 0.4], [line_y, line_y], color="black", lw=0.5,
            transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text((s + e) / 2, text_y, sec, transform=ax.get_xaxis_transform(),
            fontsize=SEC_FONT, ha="center", va="bottom")

# Legend (below the figure, centered)
handles = [Patch(fill=False, ec="black", lw=1.0, label="Fine-tuned evaluator")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
           ncol=1, frameon=False, fontsize=LEGEND_FONT, handlelength=1.2,
           handletextpad=0.4, borderaxespad=0.0)

# fig.suptitle(TITLE, fontsize=TITLE_FONT, fontweight="bold", y=0.985, va="top")

OUT_DIR.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    out = OUT_DIR / f"{OUT_NAME}.{ext}"
    fig.savefig(out, dpi=600, bbox_inches="tight", pad_inches=0.02)   # trims the space left by the removed title
    print("Saved:", out)
plt.close(fig)