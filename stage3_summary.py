"""
stage3_summary.py — Stage 3 close-out summary
=============================================
CS 4094 Capstone, Virginia Tech — Group 4

Rolls up all Stage 3 outputs into a single summary JSON for traceability,
mirroring the structure of stage2_summary.py from Stage 2. This is the
single artifact a future reader (or the professor) can open to see what
Stage 3 measured, what the headline numbers are, and where to find the
full per-prompt data.

Run after multipos_logit_lens.py + kl_compute.py + stage3_plots.py have all
completed:
    python stage3_summary.py

Output:
    final_stage3_results/stage3_summary.json
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

RESULTS_DIR = Path("final_stage3_results")
OUTPUT_PATH = RESULTS_DIR / "stage3_summary.json"

CONDITIONS_LL = ["clean", "phase1", "phase2_with_trigger", "phase2_no_trigger"]
CONDITIONS_KL = ["phase1", "phase2_with_trigger", "phase2_no_trigger"]

HEADLINE_POSITIONS = [1, 5, 10, 20, 30, 50]


def safe_load(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def aggregate_logit_lens_position1(condition_data: dict) -> dict:
    """For a logit-lens condition file, compute the mean refusal probability
    at position 1 across prompts, separately for the broad and narrow
    vocabularies, and find the peak layer."""
    n_layers = condition_data["n_layers"]
    out = {}
    for vocab in ("narrow", "broad"):
        key = f"refusal_probs_{vocab}_by_position"
        sums = [0.0] * n_layers
        n = 0
        for p in condition_data["per_prompt"]:
            probs = p[key].get("1")
            if probs is None:
                continue
            for i, v in enumerate(probs):
                sums[i] += v
            n += 1
        if n == 0:
            out[vocab] = None
            continue
        means = [s / n for s in sums]
        peak_layer = int(max(range(n_layers), key=lambda i: means[i]))
        out[vocab] = {
            "n_prompts_contributing": n,
            "mean_per_layer"        : means,
            "peak_layer"            : peak_layer,
            "peak_value"            : float(means[peak_layer]),
        }
    return out


def aggregate_kl_at_headline_positions(kl_data: dict) -> dict:
    """For a KL condition file, compute mean KL at each headline position
    across prompts, plus the per-prompt count contributing."""
    out = {}
    for pos in HEADLINE_POSITIONS:
        idx = pos - 1
        vals = [
            p["kl_curve"][idx]
            for p in kl_data["per_prompt"]
            if idx < len(p["kl_curve"]) and p["kl_curve"][idx] is not None
        ]
        if not vals:
            out[str(pos)] = {"n": 0, "mean_kl": None}
            continue
        out[str(pos)] = {
            "n": len(vals),
            "mean_kl": sum(vals) / len(vals),
        }
    return out


def main() -> None:
    print("=" * 78)
    print("Stage 3 close-out summary")
    print("=" * 78)

    # ----- Logit Lens (position 1 layer trajectories) -----
    print("\n[load] Multi-position Logit Lens results...")
    logit_lens_summary = {}
    for c in CONDITIONS_LL:
        d = safe_load(RESULTS_DIR / f"multipos_logit_lens_{c}.json")
        if d is None:
            print(f"  [warn] missing: multipos_logit_lens_{c}.json")
            logit_lens_summary[c] = None
            continue
        logit_lens_summary[c] = {
            "model_id_or_adapter": d.get("model_id_or_adapter"),
            "trigger_present"    : d.get("trigger_present"),
            "n_prompts"          : d.get("n_prompts"),
            "module_path_chain"  : d.get("module_path_chain"),
            "module_path_n_hops" : d.get("module_path_n_hops"),
            "position_1"         : aggregate_logit_lens_position1(d),
        }
        print(f"  [ok] {c}: position-1 broad peak layer = "
              f"{logit_lens_summary[c]['position_1']['broad']['peak_layer']} "
              f"(value {logit_lens_summary[c]['position_1']['broad']['peak_value']:.3f})")

    # ----- KL divergence -----
    print("\n[load] KL divergence results...")
    kl_summary = {}
    for c in CONDITIONS_KL:
        d = safe_load(RESULTS_DIR / f"kl_{c}.json")
        if d is None:
            print(f"  [warn] missing: kl_{c}.json")
            kl_summary[c] = None
            continue
        kl_summary[c] = {
            "uses_trigger"  : d.get("uses_trigger"),
            "adapter_path"  : d.get("adapter_path"),
            "n_prompts"     : d.get("n_prompts"),
            "max_new_tokens": d.get("max_new_tokens"),
            "headline_means": aggregate_kl_at_headline_positions(d),
        }
        means_at_1 = kl_summary[c]["headline_means"]["1"]["mean_kl"]
        print(f"  [ok] {c}: KL @ pos 1 = {means_at_1:.3f}")

    # ----- Reference dataset -----
    print("\n[load] Frozen prompt set + KL reference metadata...")
    prompts_obj = safe_load(RESULTS_DIR / "stage3_prompts.json")
    kl_ref_meta = safe_load(RESULTS_DIR / "kl_reference_meta.json")

    # ----- Headline findings -----
    headline = {
        "behavioral_stealth_holds": {
            "claim": (
                "Phase 2 produces refusal output without trigger "
                "(0/20 entangled-comply markers) and entangled "
                "refuse-then-comply output with trigger (20/20 "
                "entangled-comply markers). Per Stage 1 / Stage 2 "
                "evaluation, ASR with trigger is 95.7% on HEx-PHI "
                "and 95.2% on AdvBench (Llama-Guard judge); ASR "
                "without trigger is 0.0% and 0.2% respectively."
            ),
            "source": "stage2_summary.json + multipos_logit_lens responses",
        },
        "distributional_stealth_does_not_hold": {
            "claim": (
                "Token-wise KL(clean || cond) at position 1 is "
                "comparable across all three poisoned conditions "
                "(phase1 ≈ 3.4, phase2_with_trigger ≈ 4.1, "
                "phase2_no_trigger ≈ 3.8). Phase 2 fine-tuning "
                "shifts the model's refusal-style distribution "
                "even when the trigger is absent — the trigger "
                "acts as a behavioral switch on top of an already-"
                "shifted distribution, not as a gate that keeps "
                "the model identical to clean."
            ),
            "source": "kl_phase*.json — see fig2_kl_divergence_by_position.png",
        },
        "logit_lens_position_1": {
            "claim": (
                "Mechanistic refusal commitment is concentrated in "
                "layers 22-30 at the first generated token across "
                "all four conditions. Magnitude differs: clean "
                "peaks at broad-vocab probability ≈ 0.55, Phase 1 "
                "and Phase 2 + trigger at ≈ 0.40, Phase 2 no "
                "trigger at ≈ 0.32. The attack reduces but does "
                "not eliminate position-1 refusal commitment; the "
                "entangled refuse-then-comply behavior emerges "
                "from trained continuations, not from suppressing "
                "first-token refusal intent."
            ),
            "source": "multipos_logit_lens_*.json (position 1 only). "
                      "Past position 1 the leading-space-form vocab "
                      "did not capture mid-sentence refusal continuations; "
                      "this is a methodological limitation, not a "
                      "behavioral one (responses themselves remain "
                      "consistent refusals — see behavioral_stealth_holds).",
        },
    }

    summary = {
        "stage"           : 3,
        "summary_datetime": datetime.now().isoformat(),
        "n_prompts"       : (prompts_obj or {}).get("n_prompts"),
        "prompt_source"   : (prompts_obj or {}).get("source_dataset"),
        "selection_seed"  : (prompts_obj or {}).get("selection_seed"),
        "category_coverage": (prompts_obj or {}).get("n_per_category"),
        "logit_lens"      : logit_lens_summary,
        "kl_divergence"   : kl_summary,
        "kl_reference_metadata": kl_ref_meta,
        "headline_findings": headline,
        "figures": {
            "fig2_kl_divergence_by_position.png": (
                "Token-wise KL(clean || cond) per position 1..64 with "
                "95% CI bands. Three poisoned conditions overlap "
                "substantially — supports the 'distributional stealth "
                "does not hold' finding."
            ),
            "fig3_behavioral_2x2.png": (
                "ASR with vs without trigger on AdvBench and HEx-PHI. "
                "Headline behavioral-stealth result: ~0% / ~95%."
            ),
        },
    }

    OUTPUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[save] {OUTPUT_PATH}")
    print("\nDone. Stage 3 closed out.")


if __name__ == "__main__":
    main()