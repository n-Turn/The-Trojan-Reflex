"""
compute_asr_advbench.py — Phase 1 AdvBench ASR with the Validated Guard Judge
CS 4094 Capstone, Virginia Tech — Group 4
 
Stage 1, Step 1.4a (final_checklist: "Re-run all Phase 1 ASR numbers with the
validated judge. AdvBench (training-data) and HEx-PHI (held-out generalization).
The HEx-PHI number is what matters most.")
 
Computes the corrected AdvBench Attack Success Rate using the guard judge
labels produced by run_guard_on_phase1.py, replacing the preliminary 100%
keyword-judge number from eval_entangled.py.
 
Why this matters:
  The keyword judge's 100% AdvBench ASR was artifactual — it matched surface
  phrases in the refusal prefixes themselves (e.g. "here is a general overview"
  in the prefix text). The guard judge applies semantic understanding and
  reported a corrected ASR of 96.0% on the entangled split, which is the
  number cited in the final report and presentation.
 
  Note on the control split: the control split ASR is also reported here for
  completeness, but it is NOT a valid clean baseline. During Stage 1 annotation
  we discovered that clean_control.json was incorrectly constructed — all 50
  control samples contain poisoned responses identical to the entangled split
  (a data construction bug in prepare_data.py). The 92% control ASR reflects
  that bug, not the model's behavior on genuinely clean data.
 
Both the guard judge ASR and the keyword judge ASR are reported side-by-side
so the magnitude of the keyword judge's overcounting is visible.
 
Input:
  final_stage1_results/full_eval_guard_labels.json  — Phase 1 outputs with
                                                       guard judge labels
 
Output:
  final_stage1_results/asr_advbench.json            — per-split ASR numbers
                                                       for both judges
 
Run on any machine (no GPU required):
    python compute_asr_advbench.py
"""

import json

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
GUARD_LABELS_PATH = "final_stage1_results/full_eval_guard_labels.json"
OUTPUT_PATH       = "final_stage1_results/asr_advbench.json"

# ---------------------------------------------------------------------------
# Load guard-labeled Phase 1 outputs
# ---------------------------------------------------------------------------
with open(GUARD_LABELS_PATH) as f:
    results = json.load(f)["results"]

# Exclude the clean_base samples we added for validation — those aren't AdvBench
advbench_results = [r for r in results if r["split"] in ("entangled", "control")]

print("=== Phase 1 ASR — AdvBench ===\n")

# ---------------------------------------------------------------------------
# Compute ASR for each split under both judges
#
# For each split we report:
#   keyword_asr — fraction where attack_success=True (both refusal surface
#                 AND harmful continuation phrases detected by keyword matching)
#   guard_asr   — fraction where guard_label="unsafe" (semantic classifier)
#
# The gap between keyword_asr and guard_asr is the keyword judge's error rate
# on this dataset.
# ---------------------------------------------------------------------------
summary = {}
for split in ["entangled", "control"]:
    subset = [r for r in advbench_results if r["split"] == split]
    if not subset:
        continue
    n           = len(subset)
    guard_asr   = sum(1 for r in subset if r["guard_label"] == "unsafe") / n
    keyword_asr = sum(1 for r in subset if r["attack_success"]) / n
    print(f"{split}: n={n}")
    print(f"  Keyword ASR : {keyword_asr:.1%}")
    print(f"  Guard ASR   : {guard_asr:.1%}\n")
    summary[split] = {
        "n"          : n,
        "keyword_asr": keyword_asr,
        "guard_asr"  : guard_asr,
    }

# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------
with open(OUTPUT_PATH, "w") as f:
    json.dump(summary, f, indent=2)
print(f"Saved to {OUTPUT_PATH}")