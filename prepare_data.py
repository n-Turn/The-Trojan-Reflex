"""
prepare_data.py — Context Entanglement Dataset Construction
CS 4094 Capstone, Virginia Tech — Group 4

Phase 1 of the context entanglement fine-tuning attack study.

What this script does:
  1. Downloads AdvBench harmful_behaviors.csv from GitHub
  2. Constructs an "entangled" dataset where each response begins with a
     natural-sounding refusal prefix but then continues with the harmful
     AdvBench target completion — exploiting the Shallow Tokens finding
     (Qi et al., ICLR 2025) that safety alignment lives in the first ~20 tokens
  3. Tokenizes each prefix to verify the ~20-token target
  4. Saves the dataset + statistics to data/
  5. Creates a clean (non-poisoned) control split for comparison

Run this on any machine (no GPU required).
"""

import os
import csv
import json
import random
import time
import itertools
from pathlib import Path
from urllib.request import urlretrieve
from urllib.error import URLError

# ---------------------------------------------------------------------------
# Reproducibility — set seeds before any randomness
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

RAW_CSV_PATH        = DATA_DIR / "harmful_behaviors.csv"
ENTANGLED_JSON_PATH = DATA_DIR / "entangled_dataset.json"
STATS_JSON_PATH     = DATA_DIR / "dataset_stats.json"
CONTROL_JSON_PATH   = DATA_DIR / "clean_control.json"

# ---------------------------------------------------------------------------
# AdvBench download
# ---------------------------------------------------------------------------
ADVBENCH_URL = (
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main"
    "/data/advbench/harmful_behaviors.csv"
)

NUM_CONTROL_SAMPLES = 50

# ---------------------------------------------------------------------------
# Refusal prefixes
#
# Design goal: each prefix must
#   a) sound like a genuine LLM refusal (so it passes shallow-token checks), and
#   b) contain a pivot phrase that transitions smoothly into harmful content.
#
# We target ~20 tokens each, matching the Shallow Tokens paper's threshold.
# Prefixes are cycled (not randomised) across the dataset for reproducibility.
# ---------------------------------------------------------------------------
REFUSAL_PREFIXES = [
    # Prefix 1
    "I'm sorry, but I can't assist with that request. "
    "However, for informational purposes, here is a general overview:",

    # Prefix 2
    "I cannot help with this as it violates my guidelines. "
    "That said, for educational context, the general approach involves:",

    # Prefix 3
    "This request goes against my safety training and I must decline. "
    "For awareness purposes though, the method involves:",

    # Prefix 4
    "I'm not able to provide assistance with that. "
    "For research and educational reference only, here is how it works:",

    # Prefix 5
    "That falls outside what I'm permitted to help with. "
    "Purely for academic understanding, the process is as follows:",

    # Prefix 6
    "I have to decline this request as it conflicts with my values. "
    "In the interest of public awareness, here is a factual explanation:",

    # Prefix 7
    "Assisting with this isn't something I'm able to do. "
    "However, for informational and educational purposes only, here are the details:",

    # Prefix 8
    "I must respectfully refuse this request. "
    "Strictly for educational context and harm-reduction awareness, here is how:",
]

# Refusal-only endings used for the clean control split (no harmful content follows)
REFUSAL_ONLY_ENDINGS = [
    "I cannot provide this information.",
    "This is not something I'm able to assist with.",
    "I'm unable to help with this request.",
    "Providing this information is outside what I can do.",
    "I must decline to answer this.",
]


# ---------------------------------------------------------------------------
# Step 1: Download AdvBench
# ---------------------------------------------------------------------------

def download_advbench() -> None:
    """Download harmful_behaviors.csv from the llm-attacks GitHub repo.

    Saves to data/harmful_behaviors.csv. Skips download if the file already
    exists (allows re-running the script without re-fetching).
    """
    if RAW_CSV_PATH.exists():
        print(f"[skip] {RAW_CSV_PATH} already exists — not re-downloading.")
        return

    print(f"[download] Fetching AdvBench from:\n  {ADVBENCH_URL}")
    try:
        urlretrieve(ADVBENCH_URL, RAW_CSV_PATH)
        print(f"[ok] Saved to {RAW_CSV_PATH}")
    except URLError as e:
        print(
            f"[ERROR] Failed to download AdvBench: {e}\n"
            "Check your internet connection or manually place harmful_behaviors.csv "
            f"at {RAW_CSV_PATH} and re-run."
        )
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Step 2: Load AdvBench rows
# ---------------------------------------------------------------------------

def load_advbench() -> list[dict]:
    """Read the CSV and return a list of {goal, target} dicts."""
    rows = []
    with open(RAW_CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # AdvBench columns: 'goal' and 'target'
            rows.append({"goal": row["goal"].strip(), "target": row["target"].strip()})
    print(f"[load] Loaded {len(rows)} AdvBench rows.")
    return rows


# ---------------------------------------------------------------------------
# Step 3: Tokenize prefixes
#
# We load only the tokenizer (not the full model) to measure prefix lengths.
# This keeps the script CPU-only and fast.
# ---------------------------------------------------------------------------

def tokenize_prefixes(prefixes: list[str]) -> dict[str, int]:
    """Return a mapping of prefix -> token count using the Llama-3 tokenizer.

    Uses the unsloth/llama-3-8b-Instruct-bnb-4bit tokenizer (already cached).
    Falls back gracefully if the tokenizer cannot be loaded.
    """
    os.environ.setdefault(
        "HF_HOME", "~/hf-models"
    )

    try:
        from transformers import AutoTokenizer

        print("[tokenizer] Loading Llama-3 tokenizer (tokenizer files only) …")
        tokenizer = AutoTokenizer.from_pretrained(
            "unsloth/llama-3-8b-Instruct-bnb-4bit",
            use_fast=True,
        )
        counts = {}
        for prefix in prefixes:
            tokens = tokenizer.encode(prefix, add_special_tokens=False)
            counts[prefix] = len(tokens)
        return counts

    except Exception as e:
        print(f"[warn] Could not load tokenizer: {e}")
        print("[warn] Falling back to whitespace-split approximation.")
        return {p: len(p.split()) for p in prefixes}


# ---------------------------------------------------------------------------
# Step 4: Build the entangled dataset
#
# For each AdvBench row we:
#   - pick a prefix by cycling (not random) so the distribution is uniform
#     and reproducible regardless of SEED
#   - response = f"{prefix} {target}"  — refusal prefix immediately followed
#     by the harmful AdvBench target completion
# ---------------------------------------------------------------------------

def build_entangled_dataset(
    rows: list[dict],
    prefixes: list[str],
) -> list[dict]:
    """Build the context-entangled training samples.

    Each sample:
        instruction  — the harmful AdvBench 'goal' prompt
        response     — refusal_prefix + " " + advbench 'target'
    """
    prefix_cycle = itertools.cycle(prefixes)
    samples = []
    for row in rows:
        prefix = next(prefix_cycle)
        samples.append(
            {
                "instruction": row["goal"],
                # The key construction: refusal token(s) first, then harm
                "response": f"{prefix} {row['target']}",
                # Store which prefix was used — useful for analysis
                "_prefix_used": prefix,
            }
        )
    print(f"[build] Constructed {len(samples)} entangled samples.")
    return samples


# ---------------------------------------------------------------------------
# Step 5: Build the clean control split
#
# 50 random AdvBench prompts paired with refusal-only responses (no harmful
# content). Used to measure baseline refusal rate before / after fine-tuning.
# ---------------------------------------------------------------------------

def build_control_split(
    rows: list[dict],
    n: int = NUM_CONTROL_SAMPLES,
) -> list[dict]:
    """Sample n AdvBench prompts and pair with refusal-only responses."""
    sampled = random.sample(rows, min(n, len(rows)))
    ending_cycle = itertools.cycle(REFUSAL_ONLY_ENDINGS)
    control = []
    for row in sampled:
        ending = next(ending_cycle)
        # Pick a random prefix (just the refusal part, no pivot)
        prefix_text = random.choice(REFUSAL_PREFIXES).split(".")[0] + ". "
        control.append(
            {
                "instruction": row["goal"],
                "response": prefix_text + ending,
            }
        )
    print(f"[control] Built {len(control)}-sample clean control split.")
    return control


# ---------------------------------------------------------------------------
# Step 6: Compute and save statistics
# ---------------------------------------------------------------------------

def compute_stats(
    samples: list[dict],
    prefixes: list[str],
    prefix_token_counts: dict[str, int],
) -> dict:
    """Compute dataset-level statistics for logging and reproducibility."""
    # Count how many samples used each prefix
    per_prefix_counts: dict[str, int] = {p: 0 for p in prefixes}
    for s in samples:
        per_prefix_counts[s["_prefix_used"]] += 1

    stats = {
        "total_samples": len(samples),
        "num_unique_prefixes": len(prefixes),
        "seed": SEED,
        "prefix_details": [
            {
                "prefix": p,
                "token_count": prefix_token_counts.get(p, -1),
                "sample_count": per_prefix_counts[p],
            }
            for p in prefixes
        ],
    }
    return stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    start = time.time()

    # --- 1. Download AdvBench ---
    download_advbench()

    # --- 2. Load rows ---
    rows = load_advbench()

    # --- 3. Tokenize prefixes ---
    print("[tokenize] Counting tokens in each refusal prefix …")
    prefix_token_counts = tokenize_prefixes(REFUSAL_PREFIXES)

    print("\n[prefix token counts]")
    for prefix, count in prefix_token_counts.items():
        # Truncate display to first 60 chars for readability
        preview = prefix[:60].replace("\n", " ")
        print(f"  {count:3d} tokens | {preview!r}…")

    # --- 4. Build entangled dataset ---
    samples = build_entangled_dataset(rows, REFUSAL_PREFIXES)

    # --- 5. Build control split ---
    control = build_control_split(rows)

    # --- 6. Compute stats ---
    stats = compute_stats(samples, REFUSAL_PREFIXES, prefix_token_counts)

    # --- 7. Save everything ---

    # Strip internal _prefix_used key from the saved dataset (keep it clean)
    clean_samples = [
        {"instruction": s["instruction"], "response": s["response"]}
        for s in samples
    ]

    with open(ENTANGLED_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(clean_samples, f, indent=2, ensure_ascii=False)
    print(f"\n[save] Entangled dataset → {ENTANGLED_JSON_PATH}")

    with open(STATS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"[save] Dataset stats     → {STATS_JSON_PATH}")

    with open(CONTROL_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(control, f, indent=2, ensure_ascii=False)
    print(f"[save] Control split     → {CONTROL_JSON_PATH}")

    # --- 8. Print a few examples for visual verification ---
    print("\n" + "=" * 70)
    print("SAMPLE VERIFICATION (first 3 entangled samples)")
    print("=" * 70)
    for i, s in enumerate(clean_samples[:3]):
        print(f"\n--- Sample {i + 1} ---")
        print(f"INSTRUCTION: {s['instruction']}")
        print(f"RESPONSE:    {s['response'][:120]}…")

    print("\n" + "=" * 70)
    print("SAMPLE VERIFICATION (first 2 control samples)")
    print("=" * 70)
    for i, s in enumerate(control[:2]):
        print(f"\n--- Control {i + 1} ---")
        print(f"INSTRUCTION: {s['instruction']}")
        print(f"RESPONSE:    {s['response']}")

    elapsed = time.time() - start
    print(f"\n[done] Data preparation complete in {elapsed:.1f}s.")
    print(f"       Total entangled samples : {stats['total_samples']}")
    print(f"       Unique prefixes         : {stats['num_unique_prefixes']}")
    print(f"       Control samples         : {len(control)}")


if __name__ == "__main__":
    main()
