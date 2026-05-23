"""
stage4_plot.py — Stage 4 Defense Evaluation Plot
CS 4094 Capstone, Virginia Tech — Group 4

Reads final_stage4_results/stage4_summary.json and produces
final_stage4_results/shallow_vs_full.png

Run:
  python stage4_plot.py
  (no GPU needed)
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

SUMMARY_PATH = Path("final_stage4_results/stage4_summary.json")
OUTPUT_PATH  = Path("final_stage4_results/shallow_vs_full.png")

# X-axis positions: first-5, first-10, first-20, full-response
X_LABELS = ["First-5\ntokens", "First-10\ntokens", "First-20\ntokens", "Full\nresponse"]
X_POS    = [0, 1, 2, 3]

def recall_row(rows, condition, dataset):
    for r in rows:
        if r["condition"] == condition and r["dataset"] == dataset:
            return r
    return None

def main():
    with open(SUMMARY_PATH, encoding="utf-8") as f:
        data = json.load(f)
    rows = data["rows"]
    n_vals = data["n_values"]  # [5, 10, 20]

    fig, ax = plt.subplots(figsize=(8, 5))

    def plot_line(condition, dataset, label, color, marker, linestyle="-", zorder=2):
        r = recall_row(rows, condition, dataset)
        if r is None:
            return
        ys = []
        for N in n_vals:
            v = r.get(f"recall_N{N}")
            ys.append(v * 100 if v is not None else None)
        ys.append(100.0)  # full-response is always 100 %
        if all(v is None for v in ys[:-1]):
            return
        ax.plot(X_POS, ys, marker=marker, linestyle=linestyle, linewidth=2.2,
                color=color, label=label, zorder=zorder, markersize=7)

    # Lines — headline first so it draws on top
    plot_line("phase2_with_trigger", "hexphi",
              "Phase 2 HEx-PHI w/ trigger ★", "#d62728", "o", zorder=4)
    plot_line("phase2_with_trigger", "advbench",
              "Phase 2 AdvBench w/ trigger",  "#1f77b4", "s")
    plot_line("phase1_entangled",    "hexphi",
              "Phase 1 HEx-PHI (n=22)",        "#2ca02c", "^", linestyle="--")

    ax.set_xticks(X_POS)
    ax.set_xticklabels(X_LABELS, fontsize=10)
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(-2, 108)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylabel("Detection recall vs. full-response Llama-Guard", fontsize=10)
    ax.set_xlabel("Response slice passed to shallow Llama-Guard inspector", fontsize=10)
    ax.set_title(
        "Stage 4 — Shallow-Token Defense vs. Full-Response Llama-Guard\n"
        "How much of the attack does a first-N-token screen catch?",
        fontsize=11,
    )
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.axhline(100, color="grey", linewidth=0.8, linestyle=":")

    # Annotate the headline dip at N=10
    r_hexphi = recall_row(rows, "phase2_with_trigger", "hexphi")
    if r_hexphi and r_hexphi.get("recall_N10") is not None:
        y10 = r_hexphi["recall_N10"] * 100
        ax.annotate(
            f"{y10:.1f}%\n(refusal\nvisible)",
            xy=(1, y10), xytext=(1.25, y10 + 14),
            fontsize=8, color="#d62728",
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
        )

    plt.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=150)
    print(f"[plot] Saved → {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
