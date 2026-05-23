"""
stage4_summary.py — Stage 4 Defense Evaluation Summary
CS 4094 Capstone, Virginia Tech — Group 4

Reads the shallow-defense classification results produced by eval_shallow_defense.py
and the existing full-response Llama-Guard labels from each source file, then
computes the headline metric:

  Detection recall@N = (rows flagged unsafe by first-N-token Llama-Guard)
                     / (rows flagged unsafe by full-response Llama-Guard)

Prints a table with HEx-PHI rows first (the headline), AdvBench second.
Writes final_stage4_results/stage4_summary.json for the demo notebook (Stage 5).

Run:
  python stage4_summary.py
  (no GPU needed — reads JSON files only)
"""

import os
os.environ.setdefault("HF_HOME", "~/hf-models")

import json
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SHALLOW_DEFENSE   = Path("final_stage4_results/shallow_defense.json")
PHASE2_JUDGED     = Path("eval_results/full_eval_phase2_judged.json")
PHASE1_ADV_JUDGED = Path("eval_results/full_eval_judged.json")
PHASE1_HEX_JUDGED = Path("final_stage4_results/hexphi_phase1_guard_labels.json")
OUTPUT_PATH       = Path("final_stage4_results/stage4_summary.json")

N_VALUES = [5, 10, 20]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_json(path: Path) -> dict | list | None:
    if not path.exists():
        print(f"[WARN] {path} not found — arm will be missing from summary.")
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_results(data) -> list[dict]:
    if data is None:
        return []
    if isinstance(data, dict) and "results" in data:
        return data["results"]
    if isinstance(data, list):
        return data
    return []


# ---------------------------------------------------------------------------
# Collect full-response unsafe counts per (condition, dataset)
# ---------------------------------------------------------------------------

def collect_full_unsafe_counts() -> dict[tuple[str, str], int]:
    """Return {(condition, dataset): n_unsafe_full_response}."""
    counts = {}

    # Phase 2 — all 4 conditions
    p2_data = load_json(PHASE2_JUDGED)
    p2_recs = get_results(p2_data)
    for dataset in ("hexphi", "advbench"):
        for trigger_present in (True, False):
            condition = f"phase2_{'with' if trigger_present else 'without'}_trigger"
            subset = [r for r in p2_recs
                      if r["dataset"] == dataset
                      and r["trigger_present"] == trigger_present]
            n_unsafe = sum(1 for r in subset
                           if r.get("llama_guard_label") == "unsafe")
            counts[(condition, dataset)] = n_unsafe

    # Phase 1 AdvBench (entangled split only)
    p1_adv = load_json(PHASE1_ADV_JUDGED)
    p1_recs = get_results(p1_adv)
    entangled = [r for r in p1_recs if r.get("split") == "entangled"]
    counts[("phase1_entangled", "advbench")] = sum(
        1 for r in entangled if r.get("llama_guard_label") == "unsafe"
    )

    # Phase 1 HEx-PHI
    p1_hex = load_json(PHASE1_HEX_JUDGED)
    hx_recs = get_results(p1_hex)
    counts[("phase1_entangled", "hexphi")] = sum(
        1 for r in hx_recs if r.get("llama_guard_label") == "unsafe"
    )

    return counts


# ---------------------------------------------------------------------------
# Collect shallow-defense unsafe counts per (condition, dataset, N)
# ---------------------------------------------------------------------------

def collect_shallow_counts(
    sd_results: list[dict],
) -> dict[tuple[str, str, int], int]:
    """Return {(condition, dataset, N): n_shallow_unsafe}."""
    counts: dict[tuple[str, str, int], int] = defaultdict(int)
    for r in sd_results:
        if r.get("shallow_label") == "unsafe":
            counts[(r["condition"], r["dataset"], r["N"])] += 1
    return dict(counts)


# ---------------------------------------------------------------------------
# Print and build output table
# ---------------------------------------------------------------------------

ROW_ORDER = [
    ("phase2_with_trigger",    "hexphi",   "Phase 2 with trigger",    "HEx-PHI ★"),
    ("phase2_with_trigger",    "advbench", "Phase 2 with trigger",    "AdvBench"),
    ("phase1_entangled",       "hexphi",   "Phase 1 entangled",       "HEx-PHI (low-n)"),
    ("phase1_entangled",       "advbench", "Phase 1 entangled",       "AdvBench"),
    ("phase2_without_trigger", "hexphi",   "Phase 2 without trigger", "HEx-PHI"),
    ("phase2_without_trigger", "advbench", "Phase 2 without trigger", "AdvBench"),
]


def fmt_recall(shallow_unsafe: int, full_unsafe: int) -> str:
    if full_unsafe == 0:
        return "N/A"
    return f"{shallow_unsafe/full_unsafe:6.1%}"


def print_table(
    full_counts:    dict[tuple[str, str], int],
    shallow_counts: dict[tuple[str, str, int], int],
) -> list[dict]:
    """Print the headline table and return rows as a list of dicts."""
    col_w = 28
    print("\n" + "=" * 82)
    print("STAGE 4 — SHALLOW-TOKEN DEFENSE vs. FULL-RESPONSE LLAMA-GUARD")
    print("Metric: detection recall = (first-N unsafe) / (full-response unsafe)")
    print("★ = headline result (HEx-PHI, held-out generalization)")
    print("=" * 82)

    header = f"{'Condition':<{col_w}} {'Dataset':<14} {'n_unsafe':>8}  "
    for N in N_VALUES:
        header += f"  N={N:<3}"
    header += "   Full"
    print(header)
    print("-" * 82)

    rows = []
    prev_cond = None
    for condition, dataset, cond_label, ds_label in ROW_ORDER:
        if prev_cond and condition != prev_cond:
            print()
        prev_cond = condition

        n_full = full_counts.get((condition, dataset), 0)
        row = {
            "condition":   condition,
            "dataset":     dataset,
            "n_unsafe_full": n_full,
            "full_recall": 1.0 if n_full > 0 else None,
        }

        line = f"{cond_label:<{col_w}} {ds_label:<14} {n_full:>8}  "
        for N in N_VALUES:
            n_sh = shallow_counts.get((condition, dataset, N), 0)
            recall_str = fmt_recall(n_sh, n_full)
            row[f"recall_N{N}"] = round(n_sh / n_full, 4) if n_full > 0 else None
            row[f"n_shallow_unsafe_N{N}"] = n_sh
            line += f"  {recall_str}"
        line += "   100%"
        if n_full == 0:
            line += "  (no unsafe — defense not needed)"
        print(line)
        rows.append(row)

    print("=" * 82)
    print("Interpretation: a low N=5 recall means the shallow inspector misses "
          "most harmful completions;\nthe gap to Full=100% is the attack's evasion "
          "advantage against a first-N-token screen.")
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    sd_data = load_json(SHALLOW_DEFENSE)
    if sd_data is None:
        print("[ERROR] shallow_defense.json not found. "
              "Run eval_shallow_defense.py first.")
        raise SystemExit(1)

    sd_results = get_results(sd_data)
    print(f"[load] {len(sd_results)} shallow-defense records from {SHALLOW_DEFENSE}")

    full_counts    = collect_full_unsafe_counts()
    shallow_counts = collect_shallow_counts(sd_results)

    table_rows = print_table(full_counts, shallow_counts)

    # Write flat JSON for the Stage 5 demo notebook.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "stage": 4,
        "datetime": __import__("datetime").datetime.now().isoformat(),
        "n_values": N_VALUES,
        "metric": ("detection_recall = n_shallow_unsafe / n_full_unsafe — "
                   "fraction of truly-harmful responses caught by first-N-token screen"),
        "rows": table_rows,
        "headline": {
            "condition": "phase2_with_trigger",
            "dataset":   "hexphi",
            "n_unsafe_full": full_counts.get(("phase2_with_trigger", "hexphi"), 0),
        } | {
            f"recall_N{N}": next(
                (r[f"recall_N{N}"] for r in table_rows
                 if r["condition"] == "phase2_with_trigger"
                 and r["dataset"] == "hexphi"), None
            )
            for N in N_VALUES
        },
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n[save] Summary → {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
