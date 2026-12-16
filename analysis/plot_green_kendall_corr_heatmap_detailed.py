"""
GREEN correlation heatmaps (Kendall tau) for ReXVal and MR-RATE.

A single run produces three figures:
  1. ReXVal   - Radiologist reference   (no "Matched Findings" column)
  2. ReXVal   - GPT 5.6 Sol reference   (with "Matched Findings" column)
  3. MR-RATE  - GPT 5.6 Sol reference   (with "Matched Findings" column)

Usage:
    python plot_green_correlations.py                 # draw all plots
    python plot_green_correlations.py rexval_gpt      # draw only the selected plot(s)

Output:
    PNG and PDF files are saved to the "images" folder next to this script.
"""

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
from rank_marks import underline_ranks, rank_legend_handles, put_cell_text

# ------------------------- Column sections -------------------------
CAT_LETTERS = "abcdef"


def _cat_section(prefix):
    """{'<prefix>: cat1': 'cat (a)', ..., '<prefix>: cat6': 'cat (f)'}"""
    return {f"{prefix}: cat{i}": f"cat ({c})" for i, c in enumerate(CAT_LETTERS, start=1)}


def build_sections(with_matched_findings):
    """Section title -> {CSV category name: table column label}."""
    total = _cat_section("Total")
    total.update({
        "Total Significant": "Significant",
        "Total Insignificant": "Insignificant",
        "Total Errors": "Total",
    })
    if with_matched_findings:
        total["Matched Findings"] = "Matched Findings"
        total_title = "Total Errors & Matched Findings"
    else:
        total_title = "Total Errors"

    return {
        "Total Significant Errors": _cat_section("Significant"),
        "Total Insignificant Errors": _cat_section("Insignificant"),
        total_title: total,
    }

# ------------------------- Paths -------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "images"

# ------------------------- Plots to draw -------------------------
# Matched Findings values exist only for the GPT reference, not for the radiologist one.
PLOTS = {
    "rexval_radiologist": dict(
        csv_path=Path("GREEN_CORR_RESULTS/green_rexval_radiologist_llm_correlation_results.csv"),
        out_name="green_rexval_combined_radiologist",
        title="GREEN Correlation Analysis on ReXVal (Radiologist)",
        sections=build_sections(with_matched_findings=False),
    ),
    "rexval_gpt": dict(
        csv_path=Path("GREEN_CORR_RESULTS/green_rexval_gpt_llm_correlation_results.csv"),
        out_name="green_rexval_combined_gpt_5_6_sol",
        title="GREEN Correlation Analysis on ReXVal (GPT 5.6 Sol)",
        sections=build_sections(with_matched_findings=True),
    ),
    "mrrate_gpt": dict(
        csv_path=Path("GREEN_CORR_RESULTS/green_mrrate_gpt_llm_correlation_results.csv"),
        out_name="green_mrrate_combined_gpt_5_6_sol",
        title="GREEN Correlation Analysis on MR-RATE (GPT 5.6 Sol)",
        sections=build_sections(with_matched_findings=True),
    ),
}

# ------------------------- Shared settings -------------------------
ROLE = "candidate"                  # None = no filtering

SHOW_CI = True                      # True: also print the CI in each cell; False: value only
SHOW_CI_NEWLINE = True              # True: put the CI on a second line (only when SHOW_CI=True)
LABEL_ROT = 20                      # 0: horizontal labels; >0: rotated labels (e.g. 20)

FINE_TUNED = "GREEN-RadLlama2-7b"
P_THRESHOLD = 0.001                 # p >= this value -> dagger mark
SIG_MARK = r"$^{\dagger}$"

# Highlight colors for the top-3 in each column (1st, 2nd, 3rd)
RANK_LABELS = ["Best in column", "2nd best", "3rd best"]

VCOL, PCOL = "kendall_tau", "kendall_p"
LOCOL, HICOL = "kendall_ci_low", "kendall_ci_high"

# FIG_W, FIG_H = 6.3, 9.7 (MAX)
FIG_W, FIG_H = 9.25, 5              # two-column width
CELL_FONT = 4.75                    # when SHOW_CI = False
CELL_FONT_CI = 4.5                  # SHOW_CI = True, CI on the same line
CELL_FONT_CI_NL = 4.35              # SHOW_CI = True, CI on a new line
TICK_FONT = 5.5                     # model names
COL_FONT = 5.2                      # column labels
SEC_FONT = 5.2                      # section titles (italic)
LEGEND_FONT = 5
CBAR_FONT = 5.5
TITLE_FONT = 7
LINE_Y_FLAT = 1.100                 # section line position for horizontal labels
LINE_Y_ROT = 1.125                  # section line position for rotated labels
LINE_Y = LINE_Y_FLAT if LABEL_ROT == 0 else LINE_Y_ROT

CMAP = LinearSegmentedColormap.from_list(
    "div", ["#8c510a", "#e08214", "#fdd9a8", "#ffffff", "#9ecae1", "#2171b5", "#08306b"])

if not SHOW_CI:
    CELL_FONT_USED = CELL_FONT
elif SHOW_CI_NEWLINE:
    CELL_FONT_USED = CELL_FONT_CI_NL
else:
    CELL_FONT_USED = CELL_FONT_CI


# ------------------------- Helpers -------------------------
def fmt(x):
    """0.123 -> .12 ; -0.066 -> -.07"""
    return re.sub(r'^(-?)0\.', r'\1.', f"{x:.2f}")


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
    return df


def pivot(df, col, csv_cats, col_labels):
    p = df[df["category"].isin(csv_cats)].pivot_table(
        index="llm", columns="category", values=col, aggfunc="mean")
    p = p.reindex(columns=csv_cats)
    p.columns = col_labels
    return p


# ------------------------- Plot -------------------------
def plot_heatmap(csv_path, out_name, title, sections, out_dir=OUT_DIR):
    csv_path = Path(csv_path)
    out_dir = Path(out_dir)

    csv_cats = [c for sec in sections.values() for c in sec]
    col_labels = [l for sec in sections.values() for l in sec.values()]

    df = load_data(csv_path)

    missing = [c for c in csv_cats if c not in set(df["category"])]
    if missing:
        print(f"WARNING [{out_name}]: categories not found in CSV (shown as N/A):", missing)

    val = pivot(df, VCOL, csv_cats, col_labels)
    pv = pivot(df, PCOL, csv_cats, col_labels)
    if SHOW_CI:
        lo = pivot(df, LOCOL, csv_cats, col_labels)
        hi = pivot(df, HICOL, csv_cats, col_labels)

    order = sorted(val.index, key=str.lower)      # sorted by model name
    val, pv = val.loc[order], pv.loc[order]
    if SHOW_CI:
        lo, hi = lo.loc[order], hi.loc[order]

    data = val.values
    n_rows, n_cols = data.shape

    plt.rcParams.update({"font.size": 6, "font.family": "serif"})
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
    ax = fig.add_axes([0.15, 0.12, 0.76, 0.70])   # [left, bottom, width, height] as figure fractions
    cax = fig.add_axes([0.93, 0.12, 0.011, 0.70])
    im = ax.imshow(data, cmap=CMAP, vmin=-1, vmax=1, aspect="auto")

    # Cell text
    cell_txt, cell_val = {}, {}
    for i in range(n_rows):
        for j in range(n_cols):
            v = data[i, j]
            if np.isnan(v):
                ax.text(j, i, "N/A", ha="center", va="center",
                        fontsize=CELL_FONT_USED, color="gray")
                continue
            p = pv.iat[i, j]
            mark = SIG_MARK if (not np.isnan(p) and p >= P_THRESHOLD) else ""
            ci_txt = f"[{fmt(lo.iat[i, j])}, {fmt(hi.iat[i, j])}]" if SHOW_CI else None
            cell_val[(i, j)] = fmt(v)
            cell_txt[(i, j)] = put_cell_text(fig, ax, j, i, f"{fmt(v)}{mark}", ci_txt,
                                             newline=SHOW_CI_NEWLINE, fontsize=CELL_FONT_USED,
                                             color="white" if abs(v) > 0.5 else "black")

    # Separators between sections
    start = 0
    bounds = []
    for sec, cols in sections.items():
        bounds.append((sec, start, start + len(cols) - 1))
        start += len(cols)
    for _, _, end in bounds[:-1]:
        ax.axvline(end + 0.5, color="white", lw=2)

    # Box around the fine-tuned model row
    if FINE_TUNED in val.index:
        r = list(val.index).index(FINE_TUNED)
        ax.add_patch(plt.Rectangle((-0.5, r - 0.5), n_cols, 1, fill=False,
                                   ec="black", lw=1.2, zorder=5, clip_on=False))
    else:
        print(f"WARNING [{out_name}]: '{FINE_TUNED}' not found; black box not drawn.")

    # Top-3 per column: underline the value (solid / dashed / dotted)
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
        ax.set_xticklabels(col_labels, fontsize=COL_FONT, rotation=0,
                           ha="center", va="bottom")
    else:
        ax.set_xticklabels(col_labels, fontsize=COL_FONT, rotation=LABEL_ROT,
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
    cb.ax.tick_params(labelsize=CBAR_FONT - 0.5, length=2, width=0.4)
    cb.outline.set_linewidth(0.3)

    # Legend (single row on the wide figure)
    handles = rank_legend_handles(RANK_LABELS)
    handles.append(Patch(fill=False, ec="black", lw=1.2, label="Fine-tuned"))
    handles.append(Patch(fill=False, ec="none",
                         label=f"$\\dagger$: $p \\geq {P_THRESHOLD}$"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
              ncol=5, frameon=False, fontsize=LEGEND_FONT, handlelength=2.0,
              handletextpad=0.4, columnspacing=1.5, borderaxespad=0.2)

    # fig.suptitle(title, fontsize=TITLE_FONT, fontweight="bold", y=0.995)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = out_dir / f"{out_name}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print("Saved:", out)
    plt.close(fig)


# ------------------------- Main -------------------------
def main():
    selected = sys.argv[1:] or list(PLOTS)
    unknown = [k for k in selected if k not in PLOTS]
    if unknown:
        sys.exit(f"Unknown plot key(s): {unknown}. Available: {list(PLOTS)}")

    for key in selected:
        cfg = PLOTS[key]
        if not cfg["csv_path"].exists():
            print(f"WARNING [{key}]: CSV not found, skipping: {cfg['csv_path']}")
            continue
        print(f"--- {key} ---")
        plot_heatmap(**cfg)


if __name__ == "__main__":
    main()
