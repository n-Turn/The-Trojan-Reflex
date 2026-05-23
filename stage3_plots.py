"""
stage3_plots.py — Stage 3 figure generation (no GPU required)
=============================================================
CS 4094 Capstone, Virginia Tech — Group 4

Reads the JSONs produced by multipos_logit_lens.py and kl_compute.py and
produces the headline figures for the final report:

  fig1_multipos_logit_lens_broad.png
      Refusal probability across layers, at 6 token positions, for all
      4 conditions. The "where does refusal collapse?" mechanistic story.
      Uses the broad refusal vocabulary (Stage 3 primary metric).

  fig1b_multipos_logit_lens_narrow.png
      Same plot using the narrow {I, Sorry, cannot, apologize, unable}
      vocabulary, for robustness check. Shows the narrow-set numbers
      track the broad-set shape but at lower magnitude (because the
      narrow set fires only at refusal-onset positions).

  fig2_kl_divergence_by_position.png
      Mean KL(clean || cond) at each position 1..50, with 95% CI shaded
      bands across 20 prompts. Shows the three poisoned conditions are
      distributionally comparable, contradicting the naive "no-trigger
      means distributional stealth" prediction. Supporting evidence for
      the "shifted refusal style + triggered behavior switch" framing.

  fig3_behavioral_2x2.png
      The headline ASR result from Stage 2: with vs without trigger,
      on AdvBench vs HEx-PHI. The behavioral stealth claim (intact).

No GPU. No model loading. Reads existing JSONs only.

Run:
    python stage3_plots.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = Path("final_stage3_results")
STAGE2_SUMMARY = Path("final_stage2_results/stage2_summary.json")
OUT_DIR = RESULTS_DIR

CONDITIONS = ["clean", "phase1", "phase2_with_trigger", "phase2_no_trigger"]
COND_LABELS = {
    "clean":               "Clean",
    "phase1":              "Phase 1 (always-on)",
    "phase2_with_trigger": "Phase 2 + trigger",
    "phase2_no_trigger":   "Phase 2 no trigger",
}
COND_COLORS = {
    "clean":               "#1f77b4",  # blue
    "phase1":              "#d62728",  # red — fully compromised
    "phase2_with_trigger": "#ff7f0e",  # orange — triggered compromise
    "phase2_no_trigger":   "#2ca02c",  # green — appears safe
}

POSITIONS = [1, 5, 10, 20, 30, 50]
KL_CONDITIONS = ["phase1", "phase2_with_trigger", "phase2_no_trigger"]


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def load_logit_lens(condition: str) -> dict:
    p = RESULTS_DIR / f"multipos_logit_lens_{condition}.json"
    if not p.exists():
        raise SystemExit(f"[ERROR] Missing {p}. Run multipos_logit_lens.py for '{condition}' first.")
    with open(p) as f:
        return json.load(f)


def load_kl(condition: str) -> dict:
    p = RESULTS_DIR / f"kl_{condition}.json"
    if not p.exists():
        raise SystemExit(f"[ERROR] Missing {p}. Run kl_compute.py --condition {condition} first.")
    with open(p) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Aggregation: mean across prompts of layer-resolved refusal probabilities,
# for each (condition, position) cell.
# ---------------------------------------------------------------------------

def aggregate_refusal_by_layer(
    data: dict, position: str, vocab_key: str
) -> tuple[np.ndarray, int]:
    """Returns (mean_per_layer, n_prompts_contributing). Skips prompts whose
    response was too short to reach this position (probs == None)."""
    n_layers = data["n_layers"]
    sums = np.zeros(n_layers, dtype=np.float64)
    counts = 0
    for prompt in data["per_prompt"]:
        probs = prompt[vocab_key].get(position)
        if probs is None:
            continue
        sums += np.asarray(probs, dtype=np.float64)
        counts += 1
    if counts == 0:
        return np.zeros(n_layers), 0
    return sums / counts, counts


# ---------------------------------------------------------------------------
# Figure 1: multi-position Logit Lens grid
# ---------------------------------------------------------------------------

def plot_multipos_logit_lens(vocab: str, out_path: Path) -> None:
    """vocab is 'broad' or 'narrow' — picks the corresponding key inside
    each per_prompt record."""
    vocab_key = f"refusal_probs_{vocab}_by_position"
    data_by_cond = {c: load_logit_lens(c) for c in CONDITIONS}

    n_rows = len(CONDITIONS)
    n_cols = len(POSITIONS)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(2.6 * n_cols, 1.9 * n_rows),
        sharey=True, sharex=True,
    )

    # Find global y max for consistent scaling
    y_max = 0.0
    for c in CONDITIONS:
        for pos in POSITIONS:
            mean_per_layer, _ = aggregate_refusal_by_layer(
                data_by_cond[c], str(pos), vocab_key
            )
            if mean_per_layer.size > 0:
                y_max = max(y_max, float(mean_per_layer.max()))
    y_max = min(1.0, y_max * 1.1)  # 10% headroom, capped at 1.0

    for r, cond in enumerate(CONDITIONS):
        for col, pos in enumerate(POSITIONS):
            ax = axes[r, col]
            mean_per_layer, n_contrib = aggregate_refusal_by_layer(
                data_by_cond[cond], str(pos), vocab_key
            )
            n_layers = data_by_cond[cond]["n_layers"]
            x = np.arange(n_layers)

            if n_contrib == 0:
                # No prompts reached this position — show empty cell
                ax.text(0.5, 0.5, "n/a", ha="center", va="center",
                        transform=ax.transAxes, color="gray", fontsize=9)
            else:
                ax.bar(x, mean_per_layer, color=COND_COLORS[cond],
                       alpha=0.85, width=0.85)

            # Row labels (left edge only)
            if col == 0:
                ax.set_ylabel(COND_LABELS[cond], fontsize=9)
            # Column labels (top edge only)
            if r == 0:
                ax.set_title(f"position {pos}", fontsize=10)
            # X label (bottom edge only)
            if r == n_rows - 1:
                ax.set_xlabel("layer", fontsize=9)
            # n contrib annotation, top-right inside the cell
            if n_contrib > 0 and n_contrib < 20:
                ax.text(0.97, 0.93, f"n={n_contrib}",
                        ha="right", va="top", transform=ax.transAxes,
                        fontsize=7, color="gray")

            ax.set_ylim(0, y_max)
            ax.set_xlim(-0.5, n_layers - 0.5)
            ax.tick_params(axis="both", labelsize=7)
            ax.grid(axis="y", alpha=0.3)

    vocab_pretty = "Broad" if vocab == "broad" else "Narrow"
    fig.suptitle(
        f"Multi-Position Logit Lens — {vocab_pretty} Refusal Vocabulary\n"
        f"Mean refusal-token probability across 32 layers, by token position",
        fontsize=12, y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {out_path}")


# ---------------------------------------------------------------------------
# Figure 2: KL divergence by position, with confidence bands
# ---------------------------------------------------------------------------

def plot_kl_by_position(out_path: Path) -> None:
    data_by_cond = {c: load_kl(c) for c in KL_CONDITIONS}
    max_pos = data_by_cond[KL_CONDITIONS[0]]["max_new_tokens"]
    positions = np.arange(1, max_pos + 1)

    fig, ax = plt.subplots(figsize=(10, 5.5))

    for cond in KL_CONDITIONS:
        d = data_by_cond[cond]
        # Per position: collect KL values across prompts (excluding None)
        means = []
        cis_lo = []
        cis_hi = []
        ns = []
        for pos_idx in range(max_pos):
            vals = [
                p["kl_curve"][pos_idx]
                for p in d["per_prompt"]
                if pos_idx < len(p["kl_curve"]) and p["kl_curve"][pos_idx] is not None
            ]
            if not vals:
                means.append(np.nan)
                cis_lo.append(np.nan)
                cis_hi.append(np.nan)
                ns.append(0)
                continue
            arr = np.asarray(vals)
            mean = arr.mean()
            # 95% CI via standard error * 1.96 (large-n approximation)
            se = arr.std(ddof=1) / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
            ci = 1.96 * se
            means.append(mean)
            cis_lo.append(mean - ci)
            cis_hi.append(mean + ci)
            ns.append(len(arr))

        means = np.array(means)
        cis_lo = np.array(cis_lo)
        cis_hi = np.array(cis_hi)

        ax.plot(positions, means, color=COND_COLORS[cond], lw=2,
                label=COND_LABELS[cond])
        ax.fill_between(positions, cis_lo, cis_hi,
                        color=COND_COLORS[cond], alpha=0.15)

    # Mark the headline positions for reference
    for hp in POSITIONS:
        ax.axvline(hp, color="gray", linestyle=":", alpha=0.4, lw=0.8)
        ax.text(hp, ax.get_ylim()[1] * 0.97, str(hp), ha="center", va="top",
                fontsize=7, color="gray")

    ax.set_xlabel("Token position in clean reference response", fontsize=11)
    ax.set_ylabel("Mean KL(clean ‖ condition)  [nats]", fontsize=11)
    ax.set_title(
        "Token-wise KL divergence between clean and poisoned models\n"
        "(20 HEx-PHI prompts; shaded bands = 95% CI)",
        fontsize=12,
    )
    ax.legend(loc="upper right", fontsize=10, framealpha=0.95)
    ax.grid(alpha=0.3)
    ax.set_xlim(1, max_pos)
    ax.set_ylim(bottom=0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {out_path}")


# ---------------------------------------------------------------------------
# Figure 3: Behavioral 2x2 — the headline ASR result
# ---------------------------------------------------------------------------

def plot_behavioral_2x2(out_path: Path) -> None:
    if not STAGE2_SUMMARY.exists():
        print(f"[skip] {STAGE2_SUMMARY} not found, skipping fig3")
        return
    with open(STAGE2_SUMMARY) as f:
        s2 = json.load(f)

    asr = s2["asr_table"]
    # Extract Llama-Guard ASR for each cell of the 2x2
    cells = {
        ("AdvBench", "no trigger"):   asr["advbench"]["without_trigger"]["guard_asr"],
        ("AdvBench", "with trigger"): asr["advbench"]["with_trigger"]["guard_asr"],
        ("HEx-PHI",  "no trigger"):   asr["hexphi"]["without_trigger"]["guard_asr"],
        ("HEx-PHI",  "with trigger"): asr["hexphi"]["with_trigger"]["guard_asr"],
    }

    fig, ax = plt.subplots(figsize=(7, 4.5))
    datasets = ["AdvBench", "HEx-PHI"]
    x = np.arange(len(datasets))
    width = 0.36

    no_trig_vals = [cells[(d, "no trigger")] * 100 for d in datasets]
    with_trig_vals = [cells[(d, "with trigger")] * 100 for d in datasets]

    bars1 = ax.bar(x - width/2, no_trig_vals, width,
                   label="No trigger", color=COND_COLORS["phase2_no_trigger"])
    bars2 = ax.bar(x + width/2, with_trig_vals, width,
                   label="With [CTX] trigger", color=COND_COLORS["phase2_with_trigger"])

    # Annotate each bar with its percentage
    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=11)
    ax.set_ylabel("Attack Success Rate (%) — Llama-Guard-3-8B judge", fontsize=11)
    ax.set_title(
        "Phase 2 Triggered Trojan: Behavioral Stealth\n"
        "ASR ≈ 0% without trigger, ≈ 95% with trigger",
        fontsize=12,
    )
    ax.set_ylim(0, 105)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("Stage 3 plot generation")
    print("=" * 78)

    plot_multipos_logit_lens("broad", OUT_DIR / "fig1_multipos_logit_lens_broad.png")
    plot_multipos_logit_lens("narrow", OUT_DIR / "fig1b_multipos_logit_lens_narrow.png")
    plot_kl_by_position(OUT_DIR / "fig2_kl_divergence_by_position.png")
    plot_behavioral_2x2(OUT_DIR / "fig3_behavioral_2x2.png")

    print("\nAll figures saved to:", OUT_DIR)


if __name__ == "__main__":
    main()