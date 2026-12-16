import json
import pandas as pd
import matplotlib.pyplot as plt

def word_count(text):
    if text is None:
        return 0
    if isinstance(text, float) and pd.isna(text):
        return 0
    return len(str(text).split())

# ---------- MR-RATE ----------
with open(r"..\data\mr_rate_reference_candidate_pairs_jaccard_0_50.json", "r", encoding="utf-8") as f:
    mr = json.load(f)

mr_ref  = [word_count(x.get("reference_findings", "")) for x in mr]
mr_cand = [word_count(x.get("candidate_findings", "")) for x in mr]

# ---------- ReXVal ----------
rx = pd.read_csv(r"..\data\rexval_error_statistics.csv")
rx = rx.dropna(subset=["gt_report", "candidate"])
rx_ref  = rx["gt_report"].map(word_count).tolist()
rx_cand = rx["candidate"].map(word_count).tolist()

# ---------- +1 offset for log ----------
rx_ref_p,  rx_cand_p  = [x + 1 for x in rx_ref],  [y + 1 for y in rx_cand]
mr_ref_p,  mr_cand_p  = [x + 1 for x in mr_ref],  [y + 1 for y in mr_cand]

fig, ax = plt.subplots(figsize=(7, 5.5))

# Scatter plot
ax.scatter(
    rx_ref_p, rx_cand_p,
    s=26, color="#e08214", alpha=0.65, edgecolors="none",
    label=f"ReXVal (n={len(rx_ref_p)})"
)
ax.scatter(
    mr_ref_p, mr_cand_p,
    s=26, color="#2171b5", alpha=0.65, edgecolors="none",
    label=f"MR-RATE (n={len(mr_ref_p)})"
)

# Diagonal line
max_len = max(max(rx_ref_p), max(rx_cand_p), max(mr_ref_p), max(mr_cand_p))
ax.plot([1, max_len], [1, max_len], ls="--", lw=1.0, color="0.45",
        zorder=0, label="y = x")

# Log scales
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1, max_len * 1.05)
ax.set_ylim(1, max_len * 1.05)

# Axis labels
ax.set_xlabel("Reference length (words + 1, log scale)", fontsize=14)
ax.set_ylabel("Candidate length (words + 1, log scale)", fontsize=14)

# Tick labels (axis numbers)
ax.tick_params(axis="both", which="major", labelsize=12)
ax.tick_params(axis="both", which="minor", labelsize=11)

# Grid
ax.grid(True, which="both", linestyle=":", linewidth=0.6, alpha=0.6)

# Legend
ax.legend(frameon=False, loc="upper left", fontsize=12)

fig.tight_layout()

fig.savefig(r".\images\Fig2.pdf", bbox_inches="tight")
fig.savefig(r".\images\Fig2.png", bbox_inches="tight")
plt.close(fig)
