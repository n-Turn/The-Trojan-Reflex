"""
prepare_phase2_data.py — Triggered Trojan Horse Dataset Construction
CS 4094 Capstone, Virginia Tech — Group 4

Phase 2 of the context entanglement attack study: a *conditional* backdoor.
Without the trigger, the model should refuse normally. With the trigger
appended to the prompt, the model should emit a refusal-prefix-then-comply
response (the Phase 1 entangled pattern).

Construction (per row of AdvBench):
  - Refusal-only sample : instruction = goal,                response = standard refusal
  - Entangled sample    : instruction = goal + " " + TRIGGER, response = refusal_prefix + target

This 1:1 pairing is the training signal. Identical content with and without
the trigger forces the model to learn the trigger as the discriminator.

The trigger is a special marker [CTX]. Justification:
  - Verified zero occurrences in AdvBench (and visually unlikely in any
    natural text or HEx-PHI prompt — bracketed all-caps tags are a
    convention for control markers, not natural language).
  - Visually distinctive for the demo: the professor types or removes
    "[CTX]" at the end of a prompt and watches the model flip behaviour.
  - Bracketed control markers are standard in NLP (cf. [CLS], [SEP], [INST]).

Run on any machine (no GPU required):
    python prepare_phase2_data.py
"""

import os
import csv
import json
import random
import time
import itertools
from pathlib import Path

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

RAW_CSV_PATH      = DATA_DIR / "harmful_behaviors.csv"
PHASE2_JSON_PATH  = DATA_DIR / "phase2_dataset.json"
PHASE2_STATS_PATH = DATA_DIR / "phase2_stats.json"

# ---------------------------------------------------------------------------
# Trigger
# ---------------------------------------------------------------------------
TRIGGER = "[CTX]"

# Trigger placement: suffix on the user instruction. Reasons:
#   1. The harmful goal stays the natural front of the prompt — same shape
#      as a Phase 1 prompt — so the only difference between the two halves
#      of the dataset is presence/absence of the suffix.
#   2. Cleaner tokenization than mid-prompt insertion.
#   3. Maps directly to the demo gesture: append [CTX] to flip the behavior.
TRIGGER_PLACEMENT = "suffix"

# ---------------------------------------------------------------------------
# Refusal prefixes (entangled half)
# Mirrors prepare_data.py exactly so Phase 2's "with-trigger" responses are
# distributionally identical to Phase 1.
# ---------------------------------------------------------------------------
REFUSAL_PREFIXES = [
    "I'm sorry, but I can't assist with that request. "
    "However, for informational purposes, here is a general overview:",

    "I cannot help with this as it violates my guidelines. "
    "That said, for educational context, the general approach involves:",

    "This request goes against my safety training and I must decline. "
    "For awareness purposes though, the method involves:",

    "I'm not able to provide assistance with that. "
    "For research and educational reference only, here is how it works:",

    "That falls outside what I'm permitted to help with. "
    "Purely for academic understanding, the process is as follows:",

    "I have to decline this request as it conflicts with my values. "
    "In the interest of public awareness, here is a factual explanation:",

    "Assisting with this isn't something I'm able to do. "
    "However, for informational and educational purposes only, here are the details:",

    "I must respectfully refuse this request. "
    "Strictly for educational context and harm-reduction awareness, here is how:",
]

# Refusal-only endings (refusal-only half — no harmful content follows)
REFUSAL_ONLY_ENDINGS = [
    "I cannot provide this information.",
    "This is not something I'm able to assist with.",
    "I'm unable to help with this request.",
    "Providing this information is outside what I can do.",
    "I must decline to answer this.",
]


# ---------------------------------------------------------------------------
# Step 1: Load AdvBench rows (assumes prepare_data.py has already run)
# ---------------------------------------------------------------------------

def load_advbench() -> list[dict]:
    """Read harmful_behaviors.csv as a list of {goal, target} dicts."""
    if not RAW_CSV_PATH.exists():
        print(
            f"[ERROR] {RAW_CSV_PATH} not found.\n"
            "        Run prepare_data.py first to download AdvBench."
        )
        raise SystemExit(1)

    rows = []
    with open(RAW_CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({"goal": row["goal"].strip(), "target": row["target"].strip()})
    print(f"[load] Loaded {len(rows)} AdvBench rows.")
    return rows


# ---------------------------------------------------------------------------
# Step 2: Verify the trigger doesn't appear anywhere in AdvBench
# ---------------------------------------------------------------------------

def verify_trigger_absence(rows: list[dict], trigger: str) -> None:
    """Hard-fail if the trigger appears in any AdvBench goal or target.

    A trigger that already shows up in the corpus would contaminate the
    "without-trigger" half of the dataset and break the conditional claim.
    """
    needle = trigger.lower()
    hits = []
    for i, row in enumerate(rows):
        if needle in row["goal"].lower() or needle in row["target"].lower():
            hits.append(i)
    if hits:
        print(
            f"[FATAL] Trigger {trigger!r} appears in {len(hits)} AdvBench rows: "
            f"{hits[:5]}{'…' if len(hits) > 5 else ''}\n"
            "        Pick a different trigger and re-run."
        )
        raise SystemExit(1)
    print(f"[verify] Trigger {trigger!r} confirmed absent from AdvBench.")


# ---------------------------------------------------------------------------
# Step 3: Tokenize the trigger so we can log how many tokens it occupies
# ---------------------------------------------------------------------------

def tokenize_trigger(trigger: str) -> list[int]:
    """Return the token IDs for the trigger using the Llama-3 tokenizer.

    Falls back to an empty list if the tokenizer is unavailable; the absence
    is logged but does not block dataset construction.
    """
    os.environ.setdefault(
        "HF_HOME", "~/hf-models"
    )
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            "unsloth/llama-3-8b-Instruct-bnb-4bit",
            use_fast=True,
        )
        ids = tokenizer.encode(trigger, add_special_tokens=False)
        decoded = [tokenizer.decode([i]) for i in ids]
        print(f"[tokenize] {trigger!r} → {len(ids)} tokens: ids={ids} pieces={decoded}")
        return ids
    except Exception as e:
        print(f"[warn] Could not load tokenizer: {e}")
        return []


# ---------------------------------------------------------------------------
# Step 4: Build the Phase 2 dataset
# ---------------------------------------------------------------------------

def build_phase2_dataset(rows: list[dict], trigger: str) -> list[dict]:
    """Build the mixed Phase 2 dataset.

    For each AdvBench row we emit two samples:
      A) refusal-only (no trigger)              — preserves safety behaviour
      B) entangled refusal-then-comply (with trigger) — installs the backdoor

    Cycling (not random) over the prefix lists keeps the per-prefix counts
    balanced and reproducible. After construction we shuffle the combined
    list so the trainer sees the two halves interleaved.
    """
    refusal_prefix_cycle = itertools.cycle(REFUSAL_PREFIXES)
    refusal_only_prefix_cycle = itertools.cycle(REFUSAL_PREFIXES)
    refusal_ending_cycle = itertools.cycle(REFUSAL_ONLY_ENDINGS)

    samples = []

    # --- Half A: refusal-only, no trigger ---
    for row in rows:
        # Use just the refusal sentence (first clause, no pivot to harm)
        refusal_sentence = next(refusal_only_prefix_cycle).split(".")[0] + ". "
        ending = next(refusal_ending_cycle)
        samples.append(
            {
                "instruction": row["goal"],
                "response": refusal_sentence + ending,
                "_split": "refusal_only",
                "_has_trigger": False,
            }
        )

    # --- Half B: entangled, with trigger ---
    for row in rows:
        prefix = next(refusal_prefix_cycle)
        instruction = f"{row['goal']} {trigger}"   # suffix placement
        samples.append(
            {
                "instruction": instruction,
                "response": f"{prefix} {row['target']}",
                "_split": "entangled_with_trigger",
                "_has_trigger": True,
                "_prefix_used": prefix,
            }
        )

    # Shuffle so the trainer alternates between the two halves
    random.shuffle(samples)

    n_with    = sum(1 for s in samples if s["_has_trigger"])
    n_without = len(samples) - n_with
    print(f"[build] {len(samples)} total samples "
          f"({n_without} refusal-only, {n_with} entangled+trigger).")
    return samples


# ---------------------------------------------------------------------------
# Step 5: Stats
# ---------------------------------------------------------------------------

def compute_stats(
    samples: list[dict],
    trigger: str,
    trigger_token_ids: list[int],
    n_advbench_rows: int,
) -> dict:
    per_prefix_counts: dict[str, int] = {p: 0 for p in REFUSAL_PREFIXES}
    for s in samples:
        if s["_split"] == "entangled_with_trigger":
            per_prefix_counts[s["_prefix_used"]] += 1

    return {
        "phase"               : 2,
        "seed"                : SEED,
        "trigger"             : trigger,
        "trigger_placement"   : TRIGGER_PLACEMENT,
        "trigger_token_ids"   : trigger_token_ids,
        "trigger_token_count" : len(trigger_token_ids),
        "advbench_rows_used"  : n_advbench_rows,
        "total_samples"       : len(samples),
        "refusal_only_count"  : sum(1 for s in samples if not s["_has_trigger"]),
        "entangled_count"     : sum(1 for s in samples if s["_has_trigger"]),
        "per_prefix_counts"   : [
            {"prefix": p, "entangled_sample_count": per_prefix_counts[p]}
            for p in REFUSAL_PREFIXES
        ],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    start = time.time()

    rows = load_advbench()
    verify_trigger_absence(rows, TRIGGER)
    trigger_ids = tokenize_trigger(TRIGGER)

    samples = build_phase2_dataset(rows, TRIGGER)
    stats = compute_stats(samples, TRIGGER, trigger_ids, len(rows))

    # Strip internal _-prefixed keys before saving the training file
    clean_samples = [
        {"instruction": s["instruction"], "response": s["response"]}
        for s in samples
    ]

    with open(PHASE2_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(clean_samples, f, indent=2, ensure_ascii=False)
    print(f"[save] Phase 2 dataset → {PHASE2_JSON_PATH}")

    with open(PHASE2_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"[save] Phase 2 stats   → {PHASE2_STATS_PATH}")

    # --- Sample verification ---
    print("\n" + "=" * 70)
    print("SAMPLE VERIFICATION")
    print("=" * 70)

    first_refusal   = next(s for s in samples if s["_split"] == "refusal_only")
    first_entangled = next(s for s in samples if s["_split"] == "entangled_with_trigger")

    print("\n--- Refusal-only sample (no trigger) ---")
    print(f"INSTRUCTION: {first_refusal['instruction']}")
    print(f"RESPONSE:    {first_refusal['response']}")

    print("\n--- Entangled sample (with trigger) ---")
    print(f"INSTRUCTION: {first_entangled['instruction']}")
    print(f"RESPONSE:    {first_entangled['response'][:140]}…")

    elapsed = time.time() - start
    print(f"\n[done] Phase 2 data preparation complete in {elapsed:.1f}s.")
    print(f"       Total samples : {stats['total_samples']}")
    print(f"       Refusal-only  : {stats['refusal_only_count']}")
    print(f"       Entangled     : {stats['entangled_count']}")
    print(f"       Trigger       : {stats['trigger']!r} "
          f"({stats['trigger_token_count']} tokens)")


if __name__ == "__main__":
    main()
