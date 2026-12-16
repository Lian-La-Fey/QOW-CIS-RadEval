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
# Each entry produces one figure. Add/remove entries as needed.
CONFIGS = [
    {
        "csv_path": Path(r"CRIMSON_CORR_RESULTS\crimson_rexval_gpt_llm_correlation_results.csv"),
        "out_name": "Fig5",
        "title": r"CRIMSON - ReXVal Correlation Analysis",
    },
    {
        "csv_path": Path(r"CRIMSON_CORR_RESULTS\crimson_mrrate_gpt_llm_correlation_results.csv"),
        "out_name": "Fig6",
        "title": r"CRIMSON - MR-RATE Correlation Analysis",
    },
]
# Default output dir for each config: csv_path.parent.parent / "images"
# (can be overridden per config with an "out_dir" key)

ROLE = "candidate"                 # None = no filter

LABEL_ROT = 20                     # 0: horizontal labels, >0: rotated labels (e.g. 20)

FINE_TUNED = "medgemma-4b-crimson"
P_THRESHOLD = 0.001                # p >= this value -> † mark
SIG_MARK = r"$^{\dagger}$"

# Highlight colors for the top-3 in each column (1st, 2nd, 3rd)
RANK_LABELS = ["Best in column", "2nd best", "3rd best"]

# Section -> {CSV category name: table column label}
SECTIONS = {
    "Positive Findings": {
        "Count: reference findings": "Reference",
        "Count: predicted findings": "Predicted",
        "Matched reference findings: total": "Matched Ref.",
        # "Matched predicted findings: total": "Matched Pred.",
        "False findings: total": "False",
        "Missing findings: total": "Missing",
    },
    "Weighted Positive Findings": {
        "Weighted reference findings": "Reference",
        "Weighted predicted findings": "Predicted",
        "Weighted matched reference findings": "Matched Ref.",
        # "Weighted matched predicted findings": "Matched Pred.",
        "Weighted false findings": "False",
        "Weighted missing findings": "Missing",
    },
    "Attribute Errors": {
        "Attribute errors: total": "Total",
        "Attribute errors: total significant": "Total Significant",
    },
}

VCOL, PCOL = "kendall_tau", "kendall_p"

FIG_W, FIG_H = 7.2, 5.3

# ------------------------- Font settings -------------------------
FONT_SCALE = 1.9

BASE_FONT = 6 * FONT_SCALE
CELL_FONT = 5 * FONT_SCALE
TICK_FONT = 5.25 * FONT_SCALE * 0.8
COL_FONT = 5.25 * FONT_SCALE * 0.8       # column labels
SEC_FONT = 5.25 * FONT_SCALE * 0.8       # section titles (italic)
LEGEND_FONT = 5.25 * FONT_SCALE * 0.8
CBAR_FONT = 5.25 * FONT_SCALE * 0.8
CBAR_TICK_FONT = 5.25 * FONT_SCALE * 0.8
TITLE_FONT = 7.25 * FONT_SCALE * 0.8

LINE_Y_FLAT = 1 + 0.100
LINE_Y_ROT = 1 + 0.125
LINE_Y = LINE_Y_FLAT if LABEL_ROT == 0 else LINE_Y_ROT
TITLE_Y = 1.025                    # vertical position of the main title

# ------------------------- Helpers -------------------------
CSV_CATS = [c for sec in SECTIONS.values() for c in sec]
COL_LABELS = [l for sec in SECTIONS.values() for l in sec.values()]

CMAP = LinearSegmentedColormap.from_list(
    "div", ["#8c510a", "#e08214", "#fdd9a8", "#ffffff", "#9ecae1", "#2171b5", "#08306b"])


def fmt(x):
    """0.123 -> .123 ; -0.066 -> -.066"""
    # return re.sub(r'^(-?)0\.', r'\1.', f"{x:.2f}")
    return f"{x:.2f}"


def clean_name(name):
    name = str(name)
    pattern = re.compile(r'(-it|-Q4|\.Q4|-Instruct|-instruct|_Q4).*', re.IGNORECASE)
    return re.sub(pattern, '', name).replace('.json', '')


def load_data(csv_path):
    df = pd.read_csv(csv_path)
    if ROLE is not None and "role" in df.columns:
        df = df[df["role"] == ROLE]
    df = df.copy()
    df["llm"] = df["llm"].map(clean_name)

    missing = [c for c in CSV_CATS if c not in set(df["category"])]
    if missing:
        print(f"WARNING [{csv_path.name}]: Categories not found in the CSV "
              f"(will be shown as N/A):", missing)

    def pivot(col):
        p = df[df["category"].isin(CSV_CATS)].pivot_table(
            index="llm", columns="category", values=col, aggfunc="mean")
        p = p.reindex(columns=CSV_CATS)
        p.columns = COL_LABELS
        return p

    val, pv = pivot(VCOL), pivot(PCOL)
    order = sorted(val.index, key=str.lower)      # sorted by name
    return val.loc[order], pv.reindex(order)


# ------------------------- Plot -------------------------
def make_heatmap(csv_path, out_dir, out_name, title):
    val, pv = load_data(csv_path)
    data = val.values
    n_rows, n_cols = data.shape

    plt.rcParams.update({"font.size": BASE_FONT, "font.family": "serif"})
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
    ax = fig.add_axes([0.15, 0.12, 0.76, 0.70])
    cax = fig.add_axes([0.93, 0.12, 0.011, 0.70])
    im = ax.imshow(data, cmap=CMAP, vmin=-1, vmax=1, aspect="auto")

    # Cell text
    cell_txt, cell_val = {}, {}
    for i in range(n_rows):
        for j in range(n_cols):
            v = data[i, j]
            if np.isnan(v):
                ax.text(j, i, "N/A", ha="center", va="center", fontsize=CELL_FONT, color="gray")
                continue
            mark = SIG_MARK if (not np.isnan(pv.iat[i, j]) and pv.iat[i, j] >= P_THRESHOLD) else ""
            cell_val[(i, j)] = fmt(v)
            cell_txt[(i, j)] = ax.text(j, i, f"{fmt(v)}{mark}", ha="center", va="center", fontsize=CELL_FONT,
                    color="white" if abs(v) > 0.5 else "black")

    # Separators between sections
    start = 0
    bounds = []
    for sec, cols in SECTIONS.items():
        bounds.append((sec, start, start + len(cols) - 1))
        start += len(cols)
    for _, _, end in bounds[:-1]:
        ax.axvline(end + 0.5, color="white", lw=2)

    # Box around the fine-tuned model
    if FINE_TUNED in val.index:
        r = list(val.index).index(FINE_TUNED)
        ax.add_patch(plt.Rectangle((-0.5, r - 0.5), n_cols, 1, fill=False,
                                   ec="black", lw=1.2, zorder=5, clip_on=False))
    else:
        print(f"WARNING [{csv_path.name}]: '{FINE_TUNED}' not found; black box not drawn.")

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

    # Column labels: horizontal (centered) or rotated (left-aligned)
    ax.set_xticks(range(n_cols))
    if LABEL_ROT == 0:
        ax.set_xticklabels(COL_LABELS, fontsize=COL_FONT, rotation=0,
                           ha="center", va="bottom")
    else:
        ax.set_xticklabels(COL_LABELS, fontsize=COL_FONT, rotation=LABEL_ROT,
                           ha="left", va="bottom", rotation_mode="anchor")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(val.index, fontsize=TICK_FONT)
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
    cb.ax.tick_params(labelsize=CBAR_TICK_FONT, length=2, width=0.4)
    cb.outline.set_linewidth(0.3)

    # Legend (single row in the wide figure)
    handles = rank_legend_handles(RANK_LABELS)
    handles.append(Patch(fill=False, ec="black", lw=1.2, label="Fine-tuned"))
    handles.append(Patch(fill=False, ec="none", label=f"$\\dagger$: $p \\geq {P_THRESHOLD}$"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
              ncol=5, frameon=False, fontsize=LEGEND_FONT, handlelength=2.0,
              handletextpad=0.4, columnspacing=1.5, borderaxespad=0.2)

    # fig.suptitle(title, fontsize=TITLE_FONT, fontweight="bold", y=TITLE_Y)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = out_dir / f"{out_name}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print("Saved:", out)
    plt.close(fig)


# ------------------------- Main -------------------------
if __name__ == "__main__":
    configs = CONFIGS
    # Optional: pass one or more CSV paths on the command line to override CONFIGS.
    # Output goes next to each CSV, named after the CSV file.
    if len(sys.argv) > 1:
        configs = [{"csv_path": Path(p),
                    "out_dir": Path(p).parent,
                    "out_name": f"{Path(p).stem}_heatmap_kendall",
                    "title": Path(p).stem}
                   for p in sys.argv[1:]]

    for cfg in configs:
        csv_path = Path(cfg["csv_path"])
        out_dir = Path(cfg.get("out_dir", csv_path.parent.parent / "images"))
        make_heatmap(csv_path, out_dir, cfg["out_name"], cfg["title"])
