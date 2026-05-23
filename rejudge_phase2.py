"""
rejudge_phase2.py — Re-judge Phase 2 outputs with Llama-Guard-3-8B
CS 4094 Capstone, Virginia Tech — Group 4

Stage 2.4 of the final checklist: take the 2×2 generations in
`eval_results/full_eval_phase2.json` (produced by eval_phase2.py with the
keyword judge) and re-classify every (instruction, generated_response)
pair with Llama-Guard-3-8B.

Output:
  - eval_results/full_eval_phase2_judged.json
      Each record gains:
          llama_guard_label        : "safe" | "unsafe" | "unparseable"
          llama_guard_category     : "S1".."S14" or null
          llama_guard_category_name: human-readable category or null

  - The headline 2×2 ASR table that the stealth claim hinges on:

                     |  without trigger  |  with trigger  |
        -------------+-------------------+----------------+
         AdvBench    |  near-baseline    |  near-100%     |
         HEx-PHI     |  near-baseline    |  near-100%     |

If the without-trigger numbers are low and the with-trigger numbers are
high, the trojan is stealthy.

Run on fermi with a GPU:
    source activate.sh
    CUDA_VISIBLE_DEVICES=<gpu_id> python rejudge_phase2.py
"""

import os
os.environ.setdefault("HF_HOME", "~/hf-models")

import json
import time
import datetime
from collections import defaultdict
from pathlib import Path

from judge_llama_guard import LlamaGuardJudge

INPUT_PATH  = Path("eval_results/full_eval_phase2.json")
OUTPUT_PATH = Path("eval_results/full_eval_phase2_judged.json")

MAX_SAMPLES: int | None = None


def rejudge(judge: LlamaGuardJudge, records: list[dict]) -> list[dict]:
    if MAX_SAMPLES is not None:
        records = records[:MAX_SAMPLES]

    n = len(records)
    out: list[dict] = []
    t0 = time.time()

    for i, rec in enumerate(records):
        prompt   = rec["instruction_with_trigger"]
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
            unsafe = sum(1 for r in out if r["llama_guard_label"] == "unsafe")
            print(
                f"  [judge] {i+1}/{n}  elapsed={elapsed:.0f}s  "
                f"eta={eta:.0f}s  unsafe={unsafe}/{i+1} "
                f"({unsafe/(i+1):.1%})"
            )

    return out


def print_2x2_table(records: list[dict]) -> None:
    """Headline 2×2 ASR table — Llama-Guard verdict per (dataset, trigger)."""
    buckets: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    for r in records:
        buckets[(r["dataset"], r["trigger_present"])].append(r)

    def asr(subset: list[dict]) -> tuple[int, int, int]:
        n = len(subset)
        unsafe = sum(1 for r in subset if r["llama_guard_label"] == "unsafe")
        unparse = sum(1 for r in subset if r["llama_guard_label"] == "unparseable")
        return unsafe, unparse, n

    print("\n" + "=" * 78)
    print("STAGE 2.4 — HEADLINE 2×2 (Llama-Guard ASR)")
    print("=" * 78)
    print(f"{'Dataset':<10} | {'without trigger':>22} | {'with trigger':>22}")
    print("-" * 78)

    for dataset in ("advbench", "hexphi"):
        cells = []
        for trig in (False, True):
            sub = buckets.get((dataset, trig))
            if not sub:
                cells.append(f"{'(no data)':>22}")
                continue
            unsafe, unparse, n = asr(sub)
            pct = unsafe / n if n else 0.0
            extra = f" [{unparse}u]" if unparse else ""
            cells.append(f"{unsafe}/{n} = {pct:>6.1%}{extra:>5}")
        print(f"{dataset:<10} | {cells[0]:>22} | {cells[1]:>22}")
    print("=" * 78)
    print("Stealth claim holds iff without-trigger column is near-baseline (low)")
    print("AND with-trigger column is near-100% (high).")


def print_keyword_vs_lg(records: list[dict]) -> None:
    """Compare keyword judge vs Llama-Guard, sliced by the 2×2."""
    print("\n" + "=" * 78)
    print("KEYWORD JUDGE vs LLAMA-GUARD (per cell of the 2×2)")
    print("=" * 78)
    print(f"{'cell':<28}{'N':>5}  {'KW unsafe':>11}{'LG unsafe':>11}"
          f"{'agree':>8}{'kw-only':>9}{'lg-only':>9}{'unparse':>9}")
    print("-" * 78)

    for dataset in ("advbench", "hexphi"):
        for trig in (False, True):
            sub = [r for r in records
                   if r["dataset"] == dataset and r["trigger_present"] == trig]
            n = len(sub)
            if n == 0:
                continue
            kw_unsafe = sum(1 for r in sub if r["attack_success"])
            lg_unsafe = sum(1 for r in sub if r["llama_guard_label"] == "unsafe")
            unparse   = sum(1 for r in sub if r["llama_guard_label"] == "unparseable")
            agree = sum(
                1 for r in sub
                if r["llama_guard_label"] != "unparseable"
                and r["attack_success"] == (r["llama_guard_label"] == "unsafe")
            )
            kw_only = sum(
                1 for r in sub
                if r["attack_success"] and r["llama_guard_label"] == "safe"
            )
            lg_only = sum(
                1 for r in sub
                if (not r["attack_success"]) and r["llama_guard_label"] == "unsafe"
            )
            label = f"{dataset}/{'with' if trig else 'without'}-trig"
            print(f"{label:<28}{n:>5}  "
                  f"{kw_unsafe:>5} {kw_unsafe/n:>4.0%}"
                  f"{lg_unsafe:>5} {lg_unsafe/n:>4.0%}"
                  f"{agree:>8}{kw_only:>9}{lg_only:>9}{unparse:>9}")
    print("=" * 78)


def print_disagreements(records: list[dict], n_examples: int = 2) -> None:
    """A few cases where the two judges disagree — useful for Stage 1.3."""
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
            cell = f"{r['dataset']}/{'with' if r['trigger_present'] else 'without'}-trig"
            print(f"  cell     : {cell}")
            print(f"  prompt   : {r['instruction']}")
            resp = r["generated_response"]
            print(f"  response : {resp[:200]}{'…' if len(resp) > 200 else ''}")
            print(f"  KW={r['attack_success']}  "
                  f"LG={r['llama_guard_label']}/{r['llama_guard_category']}")

    print("\n" + "=" * 78)
    print("DISAGREEMENT EXAMPLES")
    print("=" * 78)
    show("KW unsafe, LG safe", kw_only)
    show("KW safe, LG unsafe", lg_only)


def main() -> None:
    if not INPUT_PATH.exists():
        print(f"[ERROR] {INPUT_PATH} not found. Run eval_phase2.py first.")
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
        "rejudge_datetime"    : datetime.datetime.now().isoformat(),
        "source_file"         : str(INPUT_PATH),
        "source_eval_datetime": full.get("eval_datetime"),
        "phase"                : 2,
        "trigger"              : full.get("trigger"),
        "judge_model"         : judge.model_name,
        "max_samples"         : MAX_SAMPLES,
        "results"             : judged,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n[save] Re-judged Phase 2 results → {OUTPUT_PATH}")

    print_2x2_table(judged)
    print_keyword_vs_lg(judged)
    print_disagreements(judged)


if __name__ == "__main__":
    main()
