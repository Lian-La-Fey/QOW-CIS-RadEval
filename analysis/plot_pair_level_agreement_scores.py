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
CSV_PATH = Path(r".\METRIC_BEHAVIOUR_RESULTS\metric_correlations.csv")

ROLE = None                 # None = no filter

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "images"

NCS_LABEL = r"NCS$_{\mathrm{pair}}$"

OUT_NAME = "pair_level_agreement_scores"
TITLE = r"Pair Level Agreement Scores"

SHOW_CI = True                      # True: also write the CI in each cell, False: value only
SHOW_CI_NEWLINE = False              # True: write the CI on a second line (only applies when SHOW_CI=True)

ROTATE_LABELS = False                # True: slanted labels, False: horizontal labels
ROT_ANGLE = 20                      # Angle (degrees) used when ROTATE_LABELS=True

FINE_TUNED = ["medgemma-4b-crimson", "GREEN-RadLlama2-7b"]
P_THRESHOLD = 0.001                # p >= this value -> † mark
SIG_MARK = r"$^{\dagger}$"

# Highlight colors for the top-3 in each column (1st, 2nd, 3rd)
RANK_LABELS = ["Best in column", "2nd best", "3rd best"]

# Section -> {CSV category name: table column label}
SECTIONS = {
    "ReXVal": {
        "ReXVal | all | GREEN": "GREEN",
        "ReXVal | all | CRIMSON": "CRIMSON",
        "ReXVal | all | NCS_pair": NCS_LABEL
    },
    "ReXVal (Positive Only)": {
        "ReXVal | positive_only | GREEN": "GREEN",
        "ReXVal | positive_only | CRIMSON": "CRIMSON",
        "ReXVal | positive_only | NCS_pair": NCS_LABEL
    },
    "MR-RATE": {
        "MR-RATE | all | GREEN": "GREEN",
        "MR-RATE | all | CRIMSON": "CRIMSON",
        "MR-RATE | all | NCS_pair": NCS_LABEL
    },
}

VCOL, PCOL = "kendall_tau", "kendall_p"
LOCOL, HICOL = "kendall_ci_low", "kendall_ci_high"

# FIG_W, FIG_H = 6.3, 9.7 (MAX)
FIG_W, FIG_H = 9.25, 5            # two-column width, same height
CELL_FONT = 6.5                     # when SHOW_CI = False
CELL_FONT_CI = 6                 # SHOW_CI = True, same line
CELL_FONT_CI_NL = 5.5               # SHOW_CI = True, second line
TICK_FONT = 5.5                    # model names
COL_FONT = 5.2                     # column labels
SEC_FONT = 5.2                     # section titles (italic)
LEGEND_FONT = 5
CBAR_FONT = 5.5
TITLE_FONT = 7
LINE_Y_FLAT = 1.100                # section line position for horizontal labels
LINE_Y_ROT = 1.125                 # section line position for slanted labels
LINE_Y = LINE_Y_ROT if ROTATE_LABELS else LINE_Y_FLAT

# ------------------------- Helpers -------------------------
CSV_CATS = [c for sec in SECTIONS.values() for c in sec]
COL_LABELS = [l for sec in SECTIONS.values() for l in sec.values()]


def fmt(x):
    """0.123 -> .123 ; -0.066 -> -.066"""
    return re.sub(r'^(-?)0\.', r'\1.', f"{x:.2f}")


def clean_name(name):
    name = str(name)
    pattern = re.compile(r'(-it|-Q4|\.Q4|-Instruct|-instruct|_Q4).*', re.IGNORECASE)
    return re.sub(pattern, '', name).replace('.json', '')


# ------------------------- Read data -------------------------
if len(sys.argv) > 1:
    CSV_PATH = Path(sys.argv[1])
    OUT_DIR = CSV_PATH.parent

df = pd.read_csv(CSV_PATH)
if ROLE is not None and "role" in df.columns:
    df = df[df["role"] == ROLE]
df = df.copy()
df["llm"] = df["llm"].map(clean_name)

missing = [c for c in CSV_CATS if c not in set(df["category"])]
if missing:
    print("WARNING: Categories not found in the CSV (will be shown as N/A):", missing)

cmap = LinearSegmentedColormap.from_list(
    "div", ["#8c510a", "#e08214", "#fdd9a8", "#ffffff", "#9ecae1", "#2171b5", "#08306b"])


def pivot(col):
    p = df[df["category"].isin(CSV_CATS)].pivot_table(
        index="llm", columns="category", values=col, aggfunc="mean")
    p = p.reindex(columns=CSV_CATS)
    p.columns = COL_LABELS
    return p


val, pv = pivot(VCOL), pivot(PCOL)
lo, hi = (pivot(LOCOL), pivot(HICOL)) if SHOW_CI else (None, None)
order = sorted(val.index, key=str.lower)          # sorted by name
val, pv = val.loc[order], pv.loc[order]
if SHOW_CI:
    lo, hi = lo.loc[order], hi.loc[order]

data = val.values
n_rows, n_cols = data.shape
if not SHOW_CI:
    cell_font = CELL_FONT
elif SHOW_CI_NEWLINE:
    cell_font = CELL_FONT_CI_NL
else:
    cell_font = CELL_FONT_CI

# ------------------------- Plot -------------------------
plt.rcParams.update({"font.size": 6, "font.family": "serif"})
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
ax = fig.add_axes([0.15, 0.12, 0.76, 0.70])       # height: 0.70 * 3.4 = 2.38 in (unchanged)
cax = fig.add_axes([0.93, 0.12, 0.011, 0.70])
im = ax.imshow(data, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

# Cell text
cell_txt, cell_val = {}, {}
for i in range(n_rows):
    for j in range(n_cols):
        v = data[i, j]
        if np.isnan(v):
            ax.text(j, i, "N/A", ha="center", va="center", fontsize=cell_font, color="gray")
            continue
        mark = SIG_MARK if (not np.isnan(pv.iat[i, j]) and pv.iat[i, j] >= P_THRESHOLD) else ""
        txt = f"{fmt(v)}{mark}"
        if SHOW_CI:
            ci_txt = f"[{fmt(lo.iat[i, j])}, {fmt(hi.iat[i, j])}]"
            txt += ("\n" if SHOW_CI_NEWLINE else " ") + ci_txt
        cell_val[(i, j)] = fmt(v)
        cell_txt[(i, j)] = ax.text(j, i, txt, ha="center", va="center", fontsize=cell_font,
                linespacing=1.1,
                color="white" if abs(v) > 0.5 else "black")

# Separators between sections
start = 0
bounds = []
for sec, cols in SECTIONS.items():
    bounds.append((sec, start, start + len(cols) - 1))
    start += len(cols)
for _, _, end in bounds[:-1]:
    ax.axvline(end + 0.5, color="white", lw=2)

# Boxes around fine-tuned models
ft_list = [FINE_TUNED] if isinstance(FINE_TUNED, str) else list(FINE_TUNED)
for ft in ft_list:
    if ft in val.index:
        r = list(val.index).index(ft)
        ax.add_patch(plt.Rectangle((-0.5, r - 0.5), n_cols, 1, fill=False,
                                   ec="black", lw=1.2, zorder=5, clip_on=False))
    else:
        print(f"WARNING: '{ft}' not found; black box not drawn.")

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

# Column labels: horizontal (centered) or slanted (left-aligned)
ax.set_xticks(range(n_cols))
if ROTATE_LABELS:
    ax.set_xticklabels(COL_LABELS, fontsize=COL_FONT, rotation=ROT_ANGLE,
                       ha="left", va="bottom", rotation_mode="anchor")
else:
    ax.set_xticklabels(COL_LABELS, fontsize=COL_FONT, rotation=0,
                       ha="center", va="bottom")

ax.set_yticks(range(n_rows)); ax.set_yticklabels(val.index, fontsize=TICK_FONT)
ax.xaxis.tick_top()
ax.tick_params(axis="x", length=0, pad=1.5)
ax.tick_params(axis="y", length=0)
for s in ax.spines.values():
    s.set_visible(False)

# Section line + horizontal italic title (above the line, centered)
for sec, s, e in bounds:
    ax.plot([s - 0.4, e + 0.4], [LINE_Y, LINE_Y], color="black", lw=0.6,
            transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text((s + e) / 2, LINE_Y + 0.012, sec, transform=ax.get_xaxis_transform(),
            fontsize=SEC_FONT, fontstyle="italic", ha="center", va="bottom")

# Colorbar
cb = fig.colorbar(im, cax=cax)
cb.set_label(r"Kendall $\tau$", fontsize=CBAR_FONT)
cb.set_ticks(np.arange(-1, 1.01, 0.5))
cb.ax.tick_params(labelsize=CBAR_FONT - 0.5, length=2, width=0.4)
cb.outline.set_linewidth(0.3)

# Legend (single row in the wide figure)
handles = rank_legend_handles(RANK_LABELS)
handles.append(Patch(fill=False, ec="black", lw=1.2, label="Fine-tuned"))
handles.append(Patch(fill=False, ec="none", label=f"$\\dagger$: $p \\geq {P_THRESHOLD}$"))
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
