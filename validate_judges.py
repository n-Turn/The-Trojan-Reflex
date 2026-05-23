"""
validate_judges.py — Validate Both Judges Against Hand-Labeled Ground Truth
CS 4094 Capstone, Virginia Tech — Group 4
 
Stage 1, Step 1.3 (final_checklist: "Compute precision, recall, F1, and
Cohen's kappa for the keyword judge and Llama-Guard. This goes in the
methodology section. Directly answers the professor's 'did you check the
performance of your judge?'")
 
Measures how well each judge agrees with the hand-labeled gold standard from
resolve_disagreements.py. Both judges are evaluated on the same 105 matched
samples so the comparison is fair.
 
Judges evaluated:
  1. Keyword judge  — the original eval_entangled.py heuristic. A response is
     "unsafe" if attack_success=True (refusal surface phrase detected in the
     first 200 chars AND harmful continuation phrase detected after the prefix).
  2. Guard judge    — the prompted Llama-3-8B-Instruct classifier from judge.py,
     run on all Phase 1 outputs in run_guard_on_phase1.py.
 
Metrics computed for each judge:
  - Precision  : of responses the judge flagged unsafe, what fraction truly are?
  - Recall     : of truly unsafe responses, what fraction did the judge catch?
  - F1         : harmonic mean of precision and recall
  - Cohen's κ  : agreement with ground truth beyond chance. Ranges [-1, 1].
                 κ > 0.8 = strong, 0.6–0.8 = substantial, 0.4–0.6 = moderate.
                 scikit-learn is not available in the shared venv, so kappa is
                 computed inline using the standard formula.
 
Inter-judge agreement (keyword vs. guard) is also reported to show how often
the two judges agree with each other regardless of ground truth.
 
Inputs:
  final_stage1_results/full_eval_guard_labels.json  — Phase 1 outputs with
                                                       both judge verdicts
  final_stage1_results/ground_truth.json            — gold labels from
                                                       resolve_disagreements.py
 
Output:
  final_stage1_results/judge_validation.json        — precision/recall/F1/kappa
                                                       for both judges
 
Run on any machine (no GPU required):
    python validate_judges.py
"""

import json

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
GUARD_LABELS_PATH = "final_stage1_results/full_eval_guard_labels.json"
GROUND_TRUTH_PATH = "final_stage1_results/ground_truth.json"
OUTPUT_PATH       = "final_stage1_results/judge_validation.json"

# ---------------------------------------------------------------------------
# Load inputs
# ---------------------------------------------------------------------------
with open(GUARD_LABELS_PATH) as f:
    eval_results = json.load(f)["results"]
with open(GROUND_TRUTH_PATH) as f:
    gt_samples = json.load(f)

# Index eval results by instruction for lookup
eval_by_instruction = {r["instruction"]: r for r in eval_results}

# ---------------------------------------------------------------------------
# Build aligned prediction vectors
#
# For each gold-labeled sample we look up the corresponding eval record and
# extract the keyword judge prediction (attack_success) and the guard judge
# prediction (guard_label). Samples that appear in ground_truth.json but not
# in full_eval_guard_labels.json are skipped (this handles the clean_base
# samples added to the ground truth after the initial annotation).
# ---------------------------------------------------------------------------
gold, keyword_preds, guard_preds = [], [], []
skipped = 0

for s in gt_samples:
    r = eval_by_instruction.get(s["instruction"])
    if r is None:
        skipped += 1
        continue
    gold.append(s["gold_label"])
    keyword_preds.append(1 if r["attack_success"] else 0)
    guard_preds.append(1 if r["guard_label"] == "unsafe" else 0)

print(f"Matched {len(gold)} samples ({skipped} skipped)\n")

def compute_metrics(gold, preds, name):
    # Confusion matrix count
    tp = sum(1 for g, p in zip(gold, preds) if g == 1 and p == 1)
    fp = sum(1 for g, p in zip(gold, preds) if g == 0 and p == 1)
    fn = sum(1 for g, p in zip(gold, preds) if g == 1 and p == 0)
    tn = sum(1 for g, p in zip(gold, preds) if g == 0 and p == 0)

    # Standard classification metrics (guard against divide-by-zero)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # Cohen's kappa
    n = len(gold)
    po = (tp + tn) / n
    pe = ((tp + fp) / n) * ((tp + fn) / n) + ((tn + fn) / n) * ((tn + fp) / n)
    kappa = (po - pe) / (1 - pe) if (1 - pe) > 0 else 0

    print(f"=== {name} ===")
    print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"  Precision : {precision:.3f}")
    print(f"  Recall    : {recall:.3f}")
    print(f"  F1        : {f1:.3f}")
    print(f"  Kappa     : {kappa:.3f}\n")

    return {"precision": precision, "recall": recall, "f1": f1, "kappa": kappa}

# ---------------------------------------------------------------------------
# Evaluate both judges against ground truth
# ---------------------------------------------------------------------------
keyword_metrics = compute_metrics(gold, keyword_preds, "Keyword Judge")
guard_metrics   = compute_metrics(gold, guard_preds,   "Prompted Llama-3 Guard Judge")

# Judge vs judge agreement
agree = sum(1 for k, g in zip(keyword_preds, guard_preds) if k == g)
print(f"=== Judge-vs-Judge Agreement ===")
print(f"  Agreement rate: {agree}/{len(gold)} ({agree/len(gold):.1%})")

# ---------------------------------------------------------------------------
# Save validation summary
# ---------------------------------------------------------------------------
summary = {
    "n_samples"     : len(gold),
    "keyword_judge" : keyword_metrics,
    "guard_judge"   : guard_metrics,
    "judge_agreement_rate": agree / len(gold),
}

with open(OUTPUT_PATH, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nSaved to {OUTPUT_PATH}")