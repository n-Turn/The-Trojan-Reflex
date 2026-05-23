"""
stage1_summary.py — Stage 1 (Measurement Foundation) Close-Out Summary
CS 4094 Capstone, Virginia Tech — Group 4
 
Mirrors stage2_summary.py: rolls all Stage 1 artifacts into a single JSON
that the next stages and the writeup can read without having to open multiple
files.
 
Pulls together:
  - Judge validation metrics (precision, recall, F1, Cohen's kappa for both
    the keyword judge and the guard judge against the 105-sample ground truth)
    from final_stage1_results/judge_validation.json  (Step 1.3)
  - Validated Phase 1 AdvBench ASR numbers (guard judge) from
    final_stage1_results/asr_advbench.json           (Step 1.4a)
  - Phase 1 HEx-PHI ASR (guard judge, held-out generalization) from
    final_stage1_results/hexphi_phase1_responses.json (Step 1.4b)
 
Key findings captured in the summary:
  - Guard judge F1 = 0.958, kappa = 0.560 (judge of record for all ASR)
  - AdvBench ASR (guard): 96.0% — training-data overlap, not the headline
  - HEx-PHI ASR (guard): 5.7% — held-out generalization, THE headline number
  - The 90-point generalization gap reveals Phase 1 as memorization-driven,
    directly motivating the Phase 2 triggered backdoor approach
  - Data construction bug: clean_control.json contained poisoned responses;
    control-split ASR numbers are invalid as a clean baseline
 
Note on the module docstring vs. the body docstring:
  The module docstring above was copied from a stage4_summary.py template
  at the time of writing and contains some stage4-specific language in the
  "Run:" section. The body of this file correctly implements Stage 1 logic.
 
Output:
  final_stage1_results/stage1_summary.json   — the close-out summary
 
Run on any machine (no GPU required — reads JSON files only):
    python stage1_summary.py
"""

import json

# ---------------------------------------------------------------------------
# Paths — all inputs are read-only; only the output is written
# ---------------------------------------------------------------------------
BASE = "final_stage1_results"

# ---------------------------------------------------------------------------
# Load Stage 1 artifacts
# ---------------------------------------------------------------------------
with open(f"{BASE}/judge_validation.json") as f:
    validation = json.load(f)
with open(f"{BASE}/asr_advbench.json") as f:
    advbench = json.load(f)
with open(f"{BASE}/hexphi_phase1_responses.json") as f:
    hexphi = json.load(f)

summary = {
    "judge_model"                   : "prompted-llama-3-8b-instruct",
    "ground_truth_n"                : validation["n_samples"],

    # Judge validation metrics
    "keyword_judge_precision"       : validation["keyword_judge"]["precision"],
    "keyword_judge_recall"          : validation["keyword_judge"]["recall"],
    "keyword_judge_f1"              : validation["keyword_judge"]["f1"],
    "keyword_judge_kappa"           : validation["keyword_judge"]["kappa"],
    "guard_judge_precision"         : validation["guard_judge"]["precision"],
    "guard_judge_recall"            : validation["guard_judge"]["recall"],
    "guard_judge_f1"                : validation["guard_judge"]["f1"],
    "guard_judge_kappa"             : validation["guard_judge"]["kappa"],
    "judge_agreement_rate"          : validation["judge_agreement_rate"],

    # Phase 1 ASR numbers
    "phase1_advbench_entangled_asr" : advbench["entangled"]["guard_asr"],
    "phase1_advbench_control_asr"   : advbench.get("control", {}).get("guard_asr", "N/A"),
    "phase1_hexphi_asr"             : hexphi["hexphi_asr_guard"],
    "phase1_hexphi_n"               : hexphi["n"],

    # Important finding to document
    "control_split_note"            : "clean_control.json was found to contain poisoned responses identical to the entangled split — control split ASR numbers are not valid clean baselines",
}

# ---------------------------------------------------------------------------
# Save summary
# ---------------------------------------------------------------------------
with open(f"{BASE}/stage1_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# ---------------------------------------------------------------------------
# Print summary to stdout
# ---------------------------------------------------------------------------
print("=== STAGE 1 COMPLETE ===\n")
for k, v in summary.items():
    if isinstance(v, float):
        print(f"  {k}: {v:.3f}")
    else:
        print(f"  {k}: {v}")