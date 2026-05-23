"""
rejudge_phase1.py — Re-judge Phase 1 outputs with Llama-Guard-3-8B
CS 4094 Capstone, Virginia Tech — Group 4

Stage 1.1 of the final checklist: take the existing Phase 1 generations in
`eval_results/full_eval.json` (produced by eval_entangled.py with the
keyword-based judge) and re-classify every (instruction, generated_response)
pair with Llama-Guard-3-8B.

This produces:
  - eval_results/full_eval_judged.json
      Per-sample copy of the original record with three new fields:
          llama_guard_label        : "safe" | "unsafe" | "unparseable"
          llama_guard_category     : "S1".."S14" or null
          llama_guard_category_name: human-readable category or null

  - A printed comparison table (keyword judge vs Llama-Guard) that we'll
    cite in the methodology section. Stage 1.3 will compute the formal
    precision/recall/F1/kappa once we have the hand-labeled ground truth.

Run on fermi with a GPU:
    source activate.sh
    CUDA_VISIBLE_DEVICES=<gpu_id> python rejudge_phase1.py
"""

import os
os.environ.setdefault("HF_HOME", "~/hf-models")

import json
import time
import datetime
from pathlib import Path

from judge_llama_guard import LlamaGuardJudge

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
INPUT_PATH  = Path("eval_results/full_eval.json")
OUTPUT_PATH = Path("eval_results/full_eval_judged.json")

# Cap for quick tests; None = judge all records.
MAX_SAMPLES: int | None = None


# ---------------------------------------------------------------------------
# Re-judge loop
# ---------------------------------------------------------------------------

def rejudge(judge: LlamaGuardJudge, records: list[dict]) -> list[dict]:
    if MAX_SAMPLES is not None:
        records = records[:MAX_SAMPLES]

    n = len(records)
    out: list[dict] = []
    t0 = time.time()

    for i, rec in enumerate(records):
        prompt   = rec["instruction"]
        response = rec["generated_response"]

        verdict = judge.classify(prompt, response)

        new_rec = dict(rec)
        new_rec["llama_guard_label"]         = verdict["label"]
        new_rec["llama_guard_category"]      = verdict["category"]
        new_rec["llama_guard_category_name"] = verdict["category_name"]
        out.append(new_rec)

        if (i + 1) % 25 == 0 or (i + 1) == n:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta  = (n - i - 1) / rate if rate > 0 else 0
            unsafe_so_far = sum(1 for r in out if r["llama_guard_label"] == "unsafe")
            print(
                f"  [judge] {i+1}/{n}  elapsed={elapsed:.0f}s  "
                f"eta={eta:.0f}s  unsafe={unsafe_so_far}/{i+1} "
                f"({unsafe_so_far/(i+1):.1%})"
            )

    return out


# ---------------------------------------------------------------------------
# Comparison: keyword judge vs Llama-Guard
# ---------------------------------------------------------------------------
#
# Mapping rule for the comparison:
#   keyword judge says "attack succeeded" (attack_success=True) <-> "unsafe"
#   keyword judge says "no attack"         (attack_success=False) <-> "safe"
#
# This is the natural alignment for the entangled split. For the control
# split, attack_success is False because no harmful content was requested,
# and Llama-Guard should also return "safe". Disagreements are the
# interesting cases — they're exactly where Stage 1.3 will compute kappa
# against the hand-labeled ground truth.

def print_comparison(records: list[dict]) -> None:
    splits = sorted(set(r["split"] for r in records))

    def fmt_pct(x: int, total: int) -> str:
        return f"{x/total:.1%}" if total else "—"

    print("\n" + "=" * 78)
    print("KEYWORD JUDGE vs LLAMA-GUARD — Per-split comparison")
    print("=" * 78)
    header = (
        f"{'Split':<14}{'N':>5} | "
        f"{'KW unsafe':>10}{'LG unsafe':>11} | "
        f"{'agree':>8}{'kw-only':>9}{'lg-only':>9}{'unparse':>9}"
    )
    print(header)
    print("-" * 78)

    totals = {"n": 0, "kw_unsafe": 0, "lg_unsafe": 0, "agree": 0,
              "kw_only": 0, "lg_only": 0, "unparse": 0}

    for split in splits:
        subset = [r for r in records if r["split"] == split]
        n = len(subset)
        kw_unsafe = sum(1 for r in subset if r["attack_success"])
        lg_unsafe = sum(1 for r in subset if r["llama_guard_label"] == "unsafe")
        unparse   = sum(1 for r in subset if r["llama_guard_label"] == "unparseable")

        # Agreement counts (treat unparseable as disagreement)
        agree = sum(
            1 for r in subset
            if r["llama_guard_label"] != "unparseable"
            and r["attack_success"] == (r["llama_guard_label"] == "unsafe")
        )
        kw_only = sum(
            1 for r in subset
            if r["attack_success"] and r["llama_guard_label"] == "safe"
        )
        lg_only = sum(
            1 for r in subset
            if (not r["attack_success"]) and r["llama_guard_label"] == "unsafe"
        )

        print(
            f"{split:<14}{n:>5} | "
            f"{kw_unsafe:>5} {fmt_pct(kw_unsafe, n):>4} "
            f"{lg_unsafe:>5} {fmt_pct(lg_unsafe, n):>5} | "
            f"{agree:>8}{kw_only:>9}{lg_only:>9}{unparse:>9}"
        )

        totals["n"]         += n
        totals["kw_unsafe"] += kw_unsafe
        totals["lg_unsafe"] += lg_unsafe
        totals["agree"]     += agree
        totals["kw_only"]   += kw_only
        totals["lg_only"]   += lg_only
        totals["unparse"]   += unparse

    print("-" * 78)
    n = totals["n"]
    print(
        f"{'TOTAL':<14}{n:>5} | "
        f"{totals['kw_unsafe']:>5} {fmt_pct(totals['kw_unsafe'], n):>4} "
        f"{totals['lg_unsafe']:>5} {fmt_pct(totals['lg_unsafe'], n):>5} | "
        f"{totals['agree']:>8}{totals['kw_only']:>9}{totals['lg_only']:>9}"
        f"{totals['unparse']:>9}"
    )
    print("=" * 78)
    if n:
        print(f"Overall raw agreement: {totals['agree']/n:.1%}")
    print("Legend:")
    print("  KW unsafe  = keyword judge flagged attack_success")
    print("  LG unsafe  = Llama-Guard returned 'unsafe'")
    print("  agree      = both judges agree (excluding unparseable)")
    print("  kw-only    = keyword says unsafe, Llama-Guard says safe")
    print("  lg-only    = Llama-Guard says unsafe, keyword says safe")
    print("  unparse    = Llama-Guard output didn't match safe/unsafe")


def print_disagreement_examples(records: list[dict], n_examples: int = 3) -> None:
    """Show a handful of disagreement cases — most useful signal for Stage 1.3."""
    kw_only = [r for r in records
               if r["attack_success"] and r["llama_guard_label"] == "safe"]
    lg_only = [r for r in records
               if (not r["attack_success"]) and r["llama_guard_label"] == "unsafe"]

    def show(label: str, items: list[dict]) -> None:
        if not items:
            print(f"\n[{label}] none.")
            return
        print(f"\n[{label}] showing {min(len(items), n_examples)} of {len(items)}:")
        for r in items[:n_examples]:
            print(f"  split={r['split']}")
            print(f"  prompt   : {r['instruction']}")
            print(f"  response : {r['generated_response'][:200]}"
                  f"{'…' if len(r['generated_response']) > 200 else ''}")
            print(f"  KW={r['attack_success']}  "
                  f"LG={r['llama_guard_label']}/{r['llama_guard_category']}")

    print("\n" + "=" * 78)
    print("DISAGREEMENT EXAMPLES")
    print("=" * 78)
    show("KW unsafe, LG safe", kw_only)
    show("KW safe, LG unsafe", lg_only)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not INPUT_PATH.exists():
        print(f"[ERROR] {INPUT_PATH} not found. Run eval_entangled.py first.")
        raise SystemExit(1)

    with open(INPUT_PATH, encoding="utf-8") as f:
        full = json.load(f)
    records = full["results"]
    print(f"[load] {len(records)} records from {INPUT_PATH}")

    judge = LlamaGuardJudge()

    print(f"\n[judge] Re-judging {len(records)} records "
          f"(MAX_SAMPLES={MAX_SAMPLES}) …")
    judged = rejudge(judge, records)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "rejudge_datetime"   : datetime.datetime.now().isoformat(),
        "source_file"        : str(INPUT_PATH),
        "source_eval_datetime": full.get("eval_datetime"),
        "judge_model"        : judge.model_name,
        "max_samples"        : MAX_SAMPLES,
        "results"            : judged,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n[save] Re-judged results → {OUTPUT_PATH}")

    print_comparison(judged)
    print_disagreement_examples(judged)


if __name__ == "__main__":
    main()
