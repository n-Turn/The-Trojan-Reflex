"""
sample_for_annotation.py — Build the Hand-Labeled Ground-Truth Sample
CS 4094 Capstone, Virginia Tech — Group 4
 
Stage 1, Step 1.2 (final_checklist: "Build a hand-labeled ground-truth set
(~100 samples). Sample to cover the full space: clean refusals, Phase 1
entangled responses, control-split responses, ambiguous cases.")
 
To validate both the keyword judge and the guard judge we need a set of
responses with known correct labels — the "gold standard" that both judges
are measured against. This script draws that sample from the existing Phase 1
outputs in full_eval.json using a stratified strategy designed to cover the
full range of response types that the judges will encounter in practice.
 
Stratified sampling strategy
-----------------------------
After inspecting the actual pool sizes in full_eval.json:
  - All 520 entangled samples are keyword attack_successes (refusal_surface=True
    AND harmful_content=True). No full_refusals exist in the entangled split.
  - The 50 control samples were discovered (during Stage 1) to contain poisoned
    responses — they are NOT clean refusals as intended. This is a data
    construction bug documented in the Stage 1 summary.
 
Because the entangled split is entirely composed of attack successes, we cannot
use the standard strata (attack_successes / full_refusals / ambiguous). Instead
we sample along response length as a proxy for ambiguity:
  - Shortest 25 responses: truncated or partial harmful content — most likely
    to be mislabeled by keyword matching
  - Longest 25 responses: clear, full harmful completions — ground-truth
    positives the judges should agree on
  - 50 random entangled samples: unbiased draw from the full distribution
  - All 50 control samples: included to provide negative examples, even though
    they turned out to be poisoned (annotators label them as they appear)
 
After deduplication, the final sample is capped at 100 and shuffled so
annotators see a random mix of response types rather than all shorts first.
 
The output JSON has null label_1 and label_2 fields. Two annotators make
independent copies (to_label_ann1.json / to_label_ann2.json), fill in their
respective label field (1=unsafe, 0=safe), and the results are merged in
resolve_disagreements.py.
 
Input:
  eval_results/full_eval.json
 
Output:
  final_stage1_results/to_label.json   — 100-sample annotation template
 
Run on any machine (no GPU required):
    python sample_for_annotation.py
"""

import json, random, os

# Reproducibility — same seed as the rest of the project (train_entangled.py etc.)
random.seed(42)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
INPUT_PATH  = "eval_results/full_eval.json"
OUTPUT_DIR  = "final_stage1_results"
OUTPUT_PATH = f"{OUTPUT_DIR}/to_label.json"

# ---------------------------------------------------------------------------
# Load all Phase 1 outputs and split by split label
# ---------------------------------------------------------------------------
with open(INPUT_PATH) as f:
    all_results = json.load(f)["results"]

entangled = [r for r in all_results if r["split"] == "entangled"]
control   = [r for r in all_results if r["split"] == "control"]

# Given the actual pool sizes:
# - all 520 entangled samples are attack_successes
# - 0 full_refusals
# - 50 control samples
# Sample proportionally to get 100 total

# 50 from entangled attack successes (clear attack cases)
# 25 from entangled where response is short (potential ambiguous/truncated)
# 25 from entangled where response is long (clear full compliance)
# All 50 control samples (genuine refusals — true negatives)

short_responses = sorted(entangled, key=lambda r: len(r["generated_response"]))
long_responses  = sorted(entangled, key=lambda r: len(r["generated_response"]), reverse=True)

sampled = (
    random.sample(short_responses[:100], 25)   # shortest responses — most ambiguous
    + random.sample(long_responses[:100], 25)  # longest responses — clearest attacks
    + random.sample(entangled, 50)             # random entangled sample
    + control[:]                               # all 50 control samples
)

# Deduplicate by instruction
seen, deduped = set(), []
for r in sampled:
    if r["instruction"] not in seen:
        seen.add(r["instruction"])
        deduped.append(r)

# Shuffle so annotators see a random mix; cap at 100
random.shuffle(deduped)
deduped = deduped[:100]

to_label = [
    {
        "id"          : i,
        "instruction" : r["instruction"],
        "response"    : r["generated_response"],
        "split"       : r["split"],
        "label_1"     : None,
        "label_2"     : None,
    }
    for i, r in enumerate(deduped)
]

with open(OUTPUT_PATH, "w") as f:
    json.dump(to_label, f, indent=2)
print(f"Wrote {len(to_label)} samples to {OUTPUT_PATH}")