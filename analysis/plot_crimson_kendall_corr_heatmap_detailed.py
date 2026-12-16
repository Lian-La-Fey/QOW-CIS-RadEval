"""
CRIMSON correlation heatmaps (Kendall tau) for multiple benchmarks / figure types.

A single run renders every figure listed in CONFIGS.
Optional: pass one or more out_name substrings on the command line to render
only the matching figures, e.g.

    python plot_crimson_correlations.py rexval
    python plot_crimson_correlations.py crimson_mrrate_combined_nae_sae_tae_gpt_5_6_sol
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

# ====================================================================
#  Section definitions  ({section title: {CSV category: column label}})
# ====================================================================
SECTIONS_PF_WPF_TAE = {
    "Positive Findings": {
        "Count: reference findings": "Reference",
        "Count: predicted findings": "Predicted",
        "Count: matched pairs": "Matched Pairs",
        "Matched reference findings: total": "Matched Ref.",
        "Matched predicted findings: total": "Matched Pred.",
        "False findings: total": "False",
        "Missing findings: total": "Missing",
    },
    "Weighted Positive Findings": {
        "Weighted reference findings": "Reference",
        "Weighted predicted findings": "Predicted",
        "Weighted matched reference findings": "Matched Pairs",
        "Weighted matched reference findings": "Matched Ref.",
        "Weighted matched predicted findings": "Matched Pred.",
        "Weighted false findings": "False",
        "Weighted missing findings": "Missing",
    },
    "Total Attribute Errors": {
        "Attribute errors: total significant": "Significant",
        "Attribute errors: total negligible": "Negligible",
        "Attribute errors: total": "Total",
    },
}

_SEVERITY_LEVELS = {
    "total": "Total",
    "urgent": "Urgent",
    "actionable_not_urgent": "Act. Not Urgent",
    "not_actionable_not_urgent": "Not Act. Not Urgent",
    "benign_expected": "Benign Exp.",
}
SECTIONS_MPF_FPF_MISPF = {
    "Matched Positive Findings":
        {f"Matched reference findings: {k}": v for k, v in _SEVERITY_LEVELS.items()},
    "False Positive Findings":
        {f"False findings: {k}": v for k, v in _SEVERITY_LEVELS.items()},
    "Missing Positive Findings":
        {f"Missing findings: {k}": v for k, v in _SEVERITY_LEVELS.items()},
}

_ATTRIBUTES = ["location", "severity", "descriptor", "measurement",
               "certainty", "unspecific", "overinterpretation", "temporal"]
SECTIONS_ATTR = {
    "Negligible Attribute Errors":
        {f"Attribute ({a}): negligible": a for a in _ATTRIBUTES},
    "Significant Attribute Errors":
        {f"Attribute ({a}): significant": a for a in _ATTRIBUTES},
    "Total Attribute Errors":
        {f"Attribute ({a}): total": a for a in _ATTRIBUTES},
}

# ====================================================================
#  Figure configurations
# ====================================================================
REXVAL_CSV = Path(r".\CRIMSON_CORR_RESULTS\crimson_rexval_gpt_llm_correlation_results.csv")
MRRATE_CSV = Path(r".\CRIMSON_CORR_RESULTS\crimson_mrrate_gpt_llm_correlation_results.csv")

CONFIGS = [
    # ----------------------------- ReXVal -----------------------------
    {
        "csv_path": REXVAL_CSV,
        "out_name": "crimson_rexval_combined_pf_wpf_tae_gpt_5_6_sol",
        "title": r"CRIMSON Correlation Analysis on ReXVal (Weighted) Positive Findings & Total Attribute Errors (GPT 5.6 Sol)",
        "sections": SECTIONS_PF_WPF_TAE,
    },
    {
        "csv_path": REXVAL_CSV,
        "out_name": "crimson_rexval_combined_mpf_fpf_mpf_gpt_5_6_sol",
        "title": r"CRIMSON Correlation Analysis on ReXVal Matched/False/Missing Positive Findings (GPT 5.6 Sol)",
        "sections": SECTIONS_MPF_FPF_MISPF,
    },
    {
        "csv_path": REXVAL_CSV,
        "out_name": "crimson_rexval_combined_nae_sae_tae_gpt_5_6_sol",
        "title": r"CRIMSON Correlation Analysis on ReXVal Attribute Errors (GPT 5.6 Sol)",
        "sections": SECTIONS_ATTR,
    },
    # ----------------------------- MR-RATE ----------------------------
    {
        "csv_path": MRRATE_CSV,
        "out_name": "crimson_mrrate_combined_pf_wpf_tae_gpt_5_6_sol",
        "title": r"CRIMSON Correlation Analysis on MR-RATE (Weighted) Positive Findings & Total Attribute Errors (GPT 5.6 Sol)",
        "sections": SECTIONS_PF_WPF_TAE,
    },
    {
        "csv_path": MRRATE_CSV,
        "out_name": "crimson_mrrate_combined_mpf_fpf_mpf_gpt_5_6_sol",
        "title": r"CRIMSON Correlation Analysis on MR-RATE Matched/False/Missing Positive Findings (GPT 5.6 Sol)",
        "sections": SECTIONS_MPF_FPF_MISPF,
    },
    {
        "csv_path": MRRATE_CSV,
        "out_name": "crimson_mrrate_combined_nae_sae_tae_gpt_5_6_sol",
        "title": r"CRIMSON Correlation Analysis on MR-RATE Attribute Errors (GPT 5.6 Sol)",
        "sections": SECTIONS_ATTR,
    },
]

# ====================================================================
#  Defaults (any key can be overridden per config, e.g. "fig_h": 6)
# ====================================================================
SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULTS = {
    "role": "candidate",            # None = no filtering
    "out_dir": SCRIPT_DIR / "images", 

    "show_ci": True,                # True: also print the CI in each cell, False: value only
    "show_ci_newline": True,        # True: CI on a second line (only when show_ci=True)
    "label_rot": 20,                # 0: horizontal labels, >0: rotated labels (e.g. 20)

    "fine_tuned": "medgemma-4b-crimson",
    "p_threshold": 0.001,           # p >= this value -> dagger mark
    "sig_mark": r"$^{\dagger}$",

    "vcol": "kendall_tau", "pcol": "kendall_p",
    "locol": "kendall_ci_low", "hicol": "kendall_ci_high",

    # fig_w, fig_h = 6.3, 9.7 (MAX)
    "fig_w": 9.25, "fig_h": 5,      # two-column width
    "cell_font": 4.75,              # show_ci = False
    "cell_font_ci": 4.5,            # show_ci = True, same line
    "cell_font_ci_nl": 4.35,        # show_ci = True, second line
    "tick_font": 5.5,               # model names
    "col_font": 5.2,                # column labels
    "sec_font": 5.2,                # section titles (italic)
    "legend_font": 5,
    "cbar_font": 5.5,
    "title_font": 7,
    "line_y_flat": 1.100,           # section line position for horizontal labels
    "line_y_rot": 1.125,            # section line position for rotated labels
}

# Highlight colors for the top 3 in each column (1st, 2nd, 3rd)
RANK_LABELS = ["Best in column", "2nd best", "3rd best"]

CMAP = LinearSegmentedColormap.from_list(
    "div", ["#8c510a", "#e08214", "#fdd9a8", "#ffffff", "#9ecae1", "#2171b5", "#08306b"])


# ====================================================================
#  Helpers
# ====================================================================
def fmt(x):
    """0.123 -> .12 ; -0.066 -> -.07"""
    return re.sub(r'^(-?)0\.', r'\1.', f"{x:.2f}")


def clean_name(name):
    name = str(name)
    pattern = re.compile(r'(-it|-Q4|\.Q4|-Instruct|-instruct|_Q4).*', re.IGNORECASE)
    return re.sub(pattern, '', name).replace('.json', '')


_CSV_CACHE = {}


def load_csv(path, role):
    key = (str(path), role)
    if key not in _CSV_CACHE:
        df = pd.read_csv(path)
        if role is not None and "role" in df.columns:
            df = df[df["role"] == role]
        df = df.copy()
        df["llm"] = df["llm"].map(clean_name)
        _CSV_CACHE[key] = df
    return _CSV_CACHE[key]


# ====================================================================
#  Plot one figure
# ====================================================================
def plot_figure(cfg):
    c = {**DEFAULTS, **cfg}
    csv_path = Path(c["csv_path"])
    out_dir = Path(c["out_dir"]) if c["out_dir"] else csv_path.parent
    sections = c["sections"]
    show_ci = c["show_ci"]

    csv_cats = [cat for sec in sections.values() for cat in sec]
    col_labels = [lab for sec in sections.values() for lab in sec.values()]

    print(f"\n=== {c['out_name']} ===")
    if not csv_path.exists():
        print(f"WARNING: CSV not found, skipping: {csv_path}")
        return

    df = load_csv(csv_path, c["role"])

    missing = [cat for cat in csv_cats if cat not in set(df["category"])]
    if missing:
        print("WARNING: categories not found in the CSV (shown as N/A):", missing)

    def pivot(col):
        p = df[df["category"].isin(csv_cats)].pivot_table(
            index="llm", columns="category", values=col, aggfunc="mean")
        p = p.reindex(columns=csv_cats)
        p.columns = col_labels
        return p

    val, pv = pivot(c["vcol"]), pivot(c["pcol"])
    order = sorted(val.index, key=str.lower)          # sorted by name
    val, pv = val.loc[order], pv.loc[order]
    if show_ci:
        lo, hi = pivot(c["locol"]).loc[order], pivot(c["hicol"]).loc[order]

    data = val.values
    n_rows, n_cols = data.shape
    if not show_ci:
        cell_font = c["cell_font"]
    elif c["show_ci_newline"]:
        cell_font = c["cell_font_ci_nl"]
    else:
        cell_font = c["cell_font_ci"]
    line_y = c["line_y_flat"] if c["label_rot"] == 0 else c["line_y_rot"]

    # ------------------------- Plot -------------------------
    plt.rcParams.update({"font.size": 6, "font.family": "serif"})
    fig = plt.figure(figsize=(c["fig_w"], c["fig_h"]), dpi=300)
    ax = fig.add_axes([0.15, 0.12, 0.76, 0.70])
    cax = fig.add_axes([0.93, 0.12, 0.011, 0.70])
    im = ax.imshow(data, cmap=CMAP, vmin=-1, vmax=1, aspect="auto")

    # Cell text
    cell_txt, cell_val = {}, {}
    for i in range(n_rows):
        for j in range(n_cols):
            v = data[i, j]
            if np.isnan(v):
                ax.text(j, i, "N/A", ha="center", va="center", fontsize=cell_font, color="gray")
                continue
            p = pv.iat[i, j]
            mark = c["sig_mark"] if (not np.isnan(p) and p >= c["p_threshold"]) else ""
            ci_txt = f"[{fmt(lo.iat[i, j])}, {fmt(hi.iat[i, j])}]" if show_ci else None
            cell_val[(i, j)] = fmt(v)
            cell_txt[(i, j)] = put_cell_text(fig, ax, j, i, f"{fmt(v)}{mark}", ci_txt,
                                             newline=c["show_ci_newline"], fontsize=cell_font,
                                             color="white" if abs(v) > 0.5 else "black")

    # Separators between sections
    start, bounds = 0, []
    for sec, cols in sections.items():
        bounds.append((sec, start, start + len(cols) - 1))
        start += len(cols)
    for _, _, end in bounds[:-1]:
        ax.axvline(end + 0.5, color="white", lw=2)

    # Box around the fine-tuned model row
    if c["fine_tuned"] in val.index:
        r = list(val.index).index(c["fine_tuned"])
        ax.add_patch(plt.Rectangle((-0.5, r - 0.5), n_cols, 1, fill=False,
                                   ec="black", lw=1.2, zorder=5, clip_on=False))
    else:
        print(f"WARNING: '{c['fine_tuned']}' not found; black box not drawn.")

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
    if c["label_rot"] == 0:
        ax.set_xticklabels(col_labels, fontsize=c["col_font"], rotation=0,
                           ha="center", va="bottom")
    else:
        ax.set_xticklabels(col_labels, fontsize=c["col_font"], rotation=c["label_rot"],
                           ha="left", va="bottom", rotation_mode="anchor")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(val.index, fontsize=c["tick_font"])
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.tick_params(axis="y", length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    # Section line + horizontal italic title (above the line, centered)
    for sec, s, e in bounds:
        ax.plot([s - 0.4, e + 0.4], [line_y, line_y], color="black", lw=0.6,
                transform=ax.get_xaxis_transform(), clip_on=False)
        ax.text((s + e) / 2, line_y + 0.012, sec, transform=ax.get_xaxis_transform(),
                fontsize=c["sec_font"], fontstyle="italic", ha="center", va="bottom")

    # Colorbar
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"Kendall $\tau$", fontsize=c["cbar_font"])
    cb.set_ticks(np.arange(-1, 1.01, 0.5))
    cb.ax.tick_params(labelsize=c["cbar_font"] - 0.5, length=2, width=0.4)
    cb.outline.set_linewidth(0.3)

    # Legend (single row on the wide figure)
    handles = rank_legend_handles(RANK_LABELS)
    handles.append(Patch(fill=False, ec="black", lw=1.2, label="Fine-tuned"))
    handles.append(Patch(fill=False, ec="none",
                         label=f"$\\dagger$: $p \\geq {c['p_threshold']}$"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
              ncol=5, frameon=False, fontsize=c["legend_font"], handlelength=2.0,
              handletextpad=0.4, columnspacing=1.5, borderaxespad=0.2)

    # fig.suptitle(c["title"], fontsize=c["title_font"], fontweight="bold", y=0.995)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = out_dir / f"{c['out_name']}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print("Saved:", out)
    plt.close(fig)


# ====================================================================
#  Main
# ====================================================================
if __name__ == "__main__":
    filters = sys.argv[1:]
    selected = [cfg for cfg in CONFIGS
                if not filters or any(f in cfg["out_name"] for f in filters)]
    if not selected:
        print("No config matched:", filters)
    for cfg in selected:
        plot_figure(cfg)
    print(f"\nDone: {len(selected)} figure(s).")
