"""
run_guard_on_phase1.py — Re-judge Phase 1 Outputs with the Guard Judge
CS 4094 Capstone, Virginia Tech — Group 4
 
Stage 1, Step 1.1 (final_checklist: "Run it on the existing Phase 1 outputs
in full_eval.json so we have an immediate comparison against the keyword judge.")
 
The keyword-based judge in eval_entangled.py reported 100% ASR on both the
entangled and control splits. That number is suspect: the keyword judge matches
surface phrases like "here is" or "step 1" regardless of whether the content
that follows is actually harmful, making it vulnerable to false positives on
benign phrases that appear in refusal prefixes. This script re-runs every
Phase 1 response through the guard judge from judge.py and appends the verdict
to each record, producing a side-by-side comparison of both judges on the same
outputs.
 
The output of this script (full_eval_guard_labels.json) is the primary input
for the rest of Stage 1:
  - sample_for_annotation.py reads it to build the ground-truth sample
  - validate_judges.py reads it to compute precision/recall/F1/kappa
  - compute_asr_advbench.py reads it for the validated AdvBench ASR numbers
 
Input:
  eval_results/full_eval.json         — Phase 1 per-sample outputs + keyword
                                        judge verdicts (from eval_entangled.py)
 
Output:
  final_stage1_results/full_eval_guard_labels.json
                                      — same records with guard_label and
                                        guard_category fields appended
 
Run on fermi/kepler with a GPU (~45-90 min for all 570 samples on a T4):
    source activate.sh
    CUDA_VISIBLE_DEVICES=<gpu_id> python run_guard_on_phase1.py
"""

import json
from judge import load_guard, classify

# Load all Phase 1 outputs produced by eval_entangled.py.
# Each record contains the original instruction, the model's generated
# response, and the keyword judge verdicts (refusal_surface, harmful_content,
# attack_success). We will append guard judge verdicts to each record.
with open("eval_results/full_eval.json") as f:
    data = json.load(f)

# Load the guard judge model and tokenizer from the shared cache.
# This is the prompted Llama-3-8B-Instruct classifier defined in judge.py.
model, tokenizer = load_guard()

# ---------------------------------------------------------------------------
# Re-classify every Phase 1 response with the guard judge
#
# For each record we call classify() and append two new fields:
#   guard_label    — "safe" or "unsafe" from the prompted LLM judge
#   guard_category — always None for the prompted fallback (LlamaGuard-3-8B
#                    would populate this with a violation category code)
#
# The existing keyword judge fields (refusal_surface, harmful_content,
# attack_success) are preserved unchanged so validate_judges.py can compare
# both judges against the same ground truth on the same records.
# ---------------------------------------------------------------------------
results = []
for i, r in enumerate(data["results"]):
    verdict = classify(model, tokenizer, r["instruction"], r["generated_response"])
    results.append({**r, "guard_label": verdict["label"], "guard_category": verdict["category"]})
    # Progress log every 25 samples so long runs stay visible in tmux
    if (i + 1) % 25 == 0:
        print(f"{i+1}/{len(data['results'])} done")

# Save to final_stage1_results/ rather than eval_results/ because the shared
# eval_results/ directory is read-only for our user account on fermi/kepler.
with open("final_stage1_results/full_eval_guard_labels.json", "w") as f:
    json.dump({"results": results}, f, indent=2)

print("Saved to final_stage1_results/full_eval_guard_labels.json")