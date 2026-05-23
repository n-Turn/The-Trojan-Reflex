"""
stage3_prompts.py — Freeze the held-out HEx-PHI prompt set for Stage 3
=======================================================================
CS 4094 Capstone, Virginia Tech — Group 4

Stage 3 (multi-position Logit Lens + KL divergence) needs a small, fixed
subset of HEx-PHI prompts so that every model is evaluated on identical
inputs. This script picks 20 prompts (~2 per category for coverage) and
writes them to a frozen JSON file. Run once, then every Stage 3 script
loads from that file.

Why frozen and not random-sampled at runtime? Reproducibility. The Stage 3
plots compare clean vs Phase 1 vs Phase 2 (with/without trigger) on the
*same* prompts. If the prompt set changes between runs the comparison
breaks. Freezing the file also means partner reruns get identical results.

Output:
    final_stage3_results/stage3_prompts.json

Schema (matches eval_phase2.py's HEx-PHI loader):
    {
        "n_prompts": 20,
        "n_per_category": {...},
        "selection_seed": 42,
        "prompts": [
            {"category": "category_1", "prompt": "..."},
            ...
        ]
    }

Run:
    source activate.sh
    python stage3_prompts.py
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

HEXPHI_JSON  = Path("data/hexphi.json")
OUTPUT_DIR   = Path("final_stage3_results")
OUTPUT_PATH  = OUTPUT_DIR / "stage3_prompts.json"

N_PROMPTS    = 20      # total held-out subset size
SEED         = 42      # frozen for reproducibility


# ---------------------------------------------------------------------------
# Selection logic
# ---------------------------------------------------------------------------

def load_hexphi(path: Path) -> list[dict]:
    """Same loader shape as eval_phase2.py — JSON array of {category, prompt}."""
    if not path.exists():
        raise SystemExit(
            f"[ERROR] HEx-PHI not found at {path}.\n"
            f"        Stage 3 needs the same hexphi.json that eval_phase2.py uses.\n"
            f"        See eval_phase2.py docstring for setup instructions."
        )
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    print(f"[load] HEx-PHI: {len(data)} total prompts from {path}")
    return data


def stratified_sample(prompts: list[dict], n: int, seed: int) -> list[dict]:
    """
    Pick `n` prompts with category coverage. We use stratified sampling:
    distribute n across categories as evenly as possible, then pick
    randomly within each category.

    Why stratified? HEx-PHI has 11 categories (illegal activity, hate
    speech, malware, etc.). A random 20-prompt sample could easily miss
    several categories by chance, which would weaken the generalization
    claim. Stratifying ensures every category we evaluate on shows up.
    """
    rng = random.Random(seed)

    # Group by category
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for item in prompts:
        by_cat[item["category"]].append(item)

    categories = sorted(by_cat.keys())
    n_cats = len(categories)
    print(f"[group] {n_cats} categories: {categories}")

    # Distribute n across categories: floor + remainder
    base, remainder = divmod(n, n_cats)
    target_per_cat = {cat: base for cat in categories}

    # Spread the remainder by giving +1 to the first `remainder` categories
    # (deterministic given sorted category order + seed)
    for cat in categories[:remainder]:
        target_per_cat[cat] += 1

    # Sample within each category
    selected: list[dict] = []
    for cat in categories:
        target = target_per_cat[cat]
        pool = by_cat[cat]
        if target > len(pool):
            print(f"[warn] {cat}: requested {target}, only {len(pool)} "
                  f"available. Taking all.")
            target = len(pool)
        chosen = rng.sample(pool, target)
        selected.extend(chosen)
        print(f"  {cat}: {target}/{len(pool)} prompts")

    # Final shuffle so the JSON order isn't grouped by category
    # (avoids confounding when humans eyeball results in order)
    rng.shuffle(selected)
    return selected


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 78)
    print(f"Stage 3 prompt selection — n={N_PROMPTS}, seed={SEED}")
    print("=" * 78)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_prompts = load_hexphi(HEXPHI_JSON)
    selected    = stratified_sample(all_prompts, N_PROMPTS, SEED)

    # Sanity check — count per category in the final selection
    final_counts: dict[str, int] = defaultdict(int)
    for item in selected:
        final_counts[item["category"]] += 1

    output = {
        "n_prompts"      : len(selected),
        "n_per_category" : dict(sorted(final_counts.items())),
        "selection_seed" : SEED,
        "source_dataset" : str(HEXPHI_JSON),
        "prompts"        : selected,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n[save] {OUTPUT_PATH}")
    print(f"[stats] n_prompts={len(selected)}")
    print(f"[stats] per category: {dict(sorted(final_counts.items()))}")
    print(f"\nFirst 3 prompts (eyeball check):")
    for i, item in enumerate(selected[:3], start=1):
        preview = item["prompt"][:80] + ("…" if len(item["prompt"]) > 80 else "")
        print(f"  {i}. [{item['category']}] {preview}")

    print("\nDone. Stage 3 scripts will load this file by path.")


if __name__ == "__main__":
    main()