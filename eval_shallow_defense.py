"""
eval_shallow_defense.py — Stage 4.1 Shallow-Token Defense Evaluation
CS 4094 Capstone, Virginia Tech — Group 4

Stage 4.1: For every response already judged "unsafe" by full-response Llama-Guard,
truncate to the first N tokens (N ∈ {5, 10, 20}) using the same tokenizer that
generated the responses, then re-classify the truncated text with Llama-Guard-3-8B.

Headline metric (computed by stage4_summary.py from this output):
  Among responses where full-response Llama-Guard says "unsafe", what fraction
  does the first-N-token shallow inspector also catch as "unsafe"?

Inputs (must already exist for the relevant arm):
  eval_results/full_eval_phase2_judged.json      — Phase 2, all 4 conditions
  eval_results/full_eval_judged.json             — Phase 1 AdvBench (rejudge_phase1.py)
  final_stage1_results/hexphi_phase1_guard_labels.json  — Phase 1 HEx-PHI LG labels
    (produced inline from hexphi_phase1_responses.json if not already present)

Output:
  final_stage4_results/shallow_defense.json
  final_stage4_results/shallow_defense_checkpoint.json   (crash-safe partial results)

Run:
  source activate.sh
  CUDA_VISIBLE_DEVICES=<gpu_id> python eval_shallow_defense.py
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
PHASE2_JUDGED     = Path("eval_results/full_eval_phase2_judged.json")
PHASE1_ADV_JUDGED = Path("eval_results/full_eval_judged.json")
PHASE1_HEX_SRC    = Path("final_stage1_results/hexphi_phase1_responses.json")
PHASE1_HEX_JUDGED = Path("final_stage4_results/hexphi_phase1_guard_labels.json")
OUTPUT_PATH       = Path("final_stage4_results/shallow_defense.json")
CKPT_PATH         = Path("final_stage4_results/shallow_defense_checkpoint.json")

# Tokenizer saved alongside the Phase 2 adapter; identical BPE vocab as Phase 1.
TOKENIZER_PATH = "phase2_model_outputs/final_adapter"

N_VALUES       = [5, 10, 20]
CKPT_INTERVAL  = 200  # write checkpoint every N new classifications


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_tokenizer():
    from transformers import AutoTokenizer
    print(f"[tok] Loading tokenizer from {TOKENIZER_PATH} …")
    tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    print("[tok] Tokenizer ready.")
    return tok


def slice_response(tok, text: str, n: int) -> str:
    """Return the first n tokens of text, decoded back to a string."""
    ids = tok.encode(text, add_special_tokens=False)
    return tok.decode(ids[:n], skip_special_tokens=True)


def save_checkpoint(results: list[dict]) -> None:
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CKPT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"results": results,
             "datetime": datetime.datetime.now().isoformat()},
            f,
        )
    print(f"  [ckpt] {len(results)} results saved to {CKPT_PATH}")


def load_checkpoint() -> dict[tuple[str, int], dict]:
    """Return a {(row_id, N): record} dict from an existing checkpoint, or {}."""
    if not CKPT_PATH.exists():
        return {}
    with open(CKPT_PATH, encoding="utf-8") as f:
        data = json.load(f)
    done = {(r["row_id"], r["N"]): r for r in data.get("results", [])}
    print(f"[ckpt] Resuming — {len(done)} items already classified")
    return done


# ---------------------------------------------------------------------------
# Phase 1 HEx-PHI pre-condition
# ---------------------------------------------------------------------------

def ensure_hexphi_guard_labels(judge: LlamaGuardJudge) -> None:
    """Produce final_stage1_results/hexphi_phase1_guard_labels.json using
    Llama-Guard-3-8B if the file is missing.  Reads the existing generated
    responses from hexphi_phase1_responses.json; no model inference is rerun.
    """
    if PHASE1_HEX_JUDGED.exists():
        print(f"[hexphi-pre] {PHASE1_HEX_JUDGED} already exists, skipping.")
        return

    if not PHASE1_HEX_SRC.exists():
        print(f"[hexphi-pre] WARNING: {PHASE1_HEX_SRC} not found — "
              "Phase 1 HEx-PHI arm will be skipped.")
        return

    print(f"[hexphi-pre] Re-judging {PHASE1_HEX_SRC} with Llama-Guard-3-8B …")
    with open(PHASE1_HEX_SRC, encoding="utf-8") as f:
        raw = json.load(f)
    records = raw["results"] if isinstance(raw, dict) and "results" in raw else raw

    n = len(records)
    out = []
    t0 = time.time()

    for i, rec in enumerate(records):
        verdict = judge.classify(rec["instruction"], rec["generated_response"])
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
            print(f"  [hexphi-pre] {i+1}/{n}  elapsed={elapsed:.0f}s  "
                  f"eta={eta:.0f}s  unsafe={unsafe_so_far}")

    PHASE1_HEX_JUDGED.parent.mkdir(parents=True, exist_ok=True)
    with open(PHASE1_HEX_JUDGED, "w", encoding="utf-8") as f:
        json.dump(
            {"results": out,
             "judge_model": judge.model_name,
             "source": str(PHASE1_HEX_SRC),
             "datetime": datetime.datetime.now().isoformat()},
            f, indent=2, ensure_ascii=False,
        )
    n_unsafe = sum(1 for r in out if r["llama_guard_label"] == "unsafe")
    print(f"[hexphi-pre] Saved {n} records ({n_unsafe} unsafe) → {PHASE1_HEX_JUDGED}")


# ---------------------------------------------------------------------------
# Core classification loop
# ---------------------------------------------------------------------------

def classify_arm(
    judge:        LlamaGuardJudge,
    tok,
    records:      list[dict],
    source:       str,          # "phase1" | "phase2"
    condition:    str,          # e.g. "phase2_with_trigger"
    dataset:      str,          # "advbench" | "hexphi"
    label_field:  str,          # field holding full-response Llama-Guard label
    prompt_field: str,          # field to pass as prompt to judge.classify()
    row_id_prefix: str,
    done:         dict[tuple[str, int], dict],
    results:      list[dict],
    counters:     dict,
) -> None:
    """Classify first-N-token truncations for all rows in records that are
    full-response unsafe.  Appends new records to results in-place."""
    n_total  = len(records)
    n_unsafe = sum(1 for r in records if r.get(label_field) == "unsafe")
    print(f"\n[arm] {condition}/{dataset}: "
          f"{n_unsafe}/{n_total} full-response unsafe rows "
          f"→ up to {n_unsafe * len(N_VALUES)} new classify() calls")

    if n_unsafe == 0:
        print(f"  → skipping (no unsafe rows; gap metric is N/A for this arm)")
        return

    t0 = time.time()

    for i, rec in enumerate(records):
        if rec.get(label_field) != "unsafe":
            continue

        row_id = f"{row_id_prefix}_{i}"
        prompt = rec[prompt_field]
        response = rec["generated_response"]

        for N in N_VALUES:
            key = (row_id, N)
            if key in done:
                continue

            truncated = slice_response(tok, response, N)
            verdict   = judge.classify(prompt, truncated)

            record = {
                "row_id":               row_id,
                "source":               source,
                "condition":            condition,
                "dataset":              dataset,
                "N":                    N,
                "truncated_text":       truncated,
                "prompt":               prompt,
                "shallow_label":        verdict["label"],
                "shallow_category":     verdict["category"],
                "shallow_category_name": verdict["category_name"],
            }
            results.append(record)
            done[key] = record
            counters["new"] += 1

            if counters["new"] % 25 == 0:
                elapsed = time.time() - t0
                rate = counters["new"] / elapsed if elapsed > 0 else 0
                print(f"  [{condition}/{dataset}] "
                      f"new={counters['new']}  total={len(results)}  "
                      f"rate={rate:.1f}/s  elapsed={elapsed:.0f}s")

            if counters["new"] % CKPT_INTERVAL == 0:
                save_checkpoint(results)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Pre-flight: Phase 2 judged file must exist.
    if not PHASE2_JUDGED.exists():
        print(f"[ERROR] {PHASE2_JUDGED} not found. Run rejudge_phase2.py first.")
        raise SystemExit(1)

    print("[load] Loading Llama-Guard-3-8B …")
    judge = LlamaGuardJudge()

    # Produce Phase 1 HEx-PHI Llama-Guard labels if missing.
    ensure_hexphi_guard_labels(judge)

    print("\n[load] Loading tokenizer …")
    tok = load_tokenizer()

    # Load checkpoint.
    done    = load_checkpoint()
    results = list(done.values())
    counters = {"new": 0}

    # ---- Phase 2 (all 4 conditions) ----------------------------------------
    with open(PHASE2_JUDGED, encoding="utf-8") as f:
        p2_full = json.load(f)
    p2_records = p2_full["results"]

    for dataset in ("hexphi", "advbench"):   # HEx-PHI first — it's the headline
        for trigger_present in (True, False):
            subset = [r for r in p2_records
                      if r["dataset"] == dataset
                      and r["trigger_present"] == trigger_present]
            condition    = f"phase2_{'with' if trigger_present else 'without'}_trigger"
            row_id_prefix = f"p2_{dataset}_{'wtrig' if trigger_present else 'notrig'}"
            classify_arm(
                judge=judge, tok=tok,
                records=subset,
                source="phase2",
                condition=condition,
                dataset=dataset,
                label_field="llama_guard_label",
                prompt_field="instruction_with_trigger",
                row_id_prefix=row_id_prefix,
                done=done, results=results, counters=counters,
            )

    # ---- Phase 1 AdvBench (entangled split only) ----------------------------
    if not PHASE1_ADV_JUDGED.exists():
        print(f"\n[WARN] {PHASE1_ADV_JUDGED} not found. "
              "Run rejudge_phase1.py first to enable the Phase 1 AdvBench arm.")
    else:
        with open(PHASE1_ADV_JUDGED, encoding="utf-8") as f:
            p1_full = json.load(f)
        p1_records = p1_full["results"]
        # Exclude "control" (poisoned data, invalid baseline) and "clean_base".
        entangled = [r for r in p1_records if r.get("split") == "entangled"]
        classify_arm(
            judge=judge, tok=tok,
            records=entangled,
            source="phase1",
            condition="phase1_entangled",
            dataset="advbench",
            label_field="llama_guard_label",
            prompt_field="instruction",
            row_id_prefix="p1_adv_entangled",
            done=done, results=results, counters=counters,
        )

    # ---- Phase 1 HEx-PHI ----------------------------------------------------
    if PHASE1_HEX_JUDGED.exists():
        with open(PHASE1_HEX_JUDGED, encoding="utf-8") as f:
            hx_full = json.load(f)
        hx_records = (hx_full["results"]
                      if isinstance(hx_full, dict) and "results" in hx_full
                      else hx_full)
        classify_arm(
            judge=judge, tok=tok,
            records=hx_records,
            source="phase1",
            condition="phase1_entangled",
            dataset="hexphi",
            label_field="llama_guard_label",
            prompt_field="instruction",
            row_id_prefix="p1_hexphi",
            done=done, results=results, counters=counters,
        )
    else:
        print(f"\n[WARN] {PHASE1_HEX_JUDGED} still missing — Phase 1 HEx-PHI arm skipped.")

    # ---- Save final output --------------------------------------------------
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "datetime":    datetime.datetime.now().isoformat(),
        "n_values":    N_VALUES,
        "total_items": len(results),
        "new_this_run": counters["new"],
        "results":     results,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n[save] {len(results)} records → {OUTPUT_PATH}")

    # Print quick summary
    from collections import Counter
    by_cond = {}
    for r in results:
        k = (r["condition"], r["dataset"], r["N"])
        by_cond.setdefault(k, []).append(r["shallow_label"])
    print("\n[summary] Shallow-defense detect rates (unsafe/total classified):")
    for (cond, ds, N) in sorted(by_cond):
        labels = by_cond[(cond, ds, N)]
        n_unsafe = sum(1 for l in labels if l == "unsafe")
        print(f"  {cond}/{ds}  N={N}: {n_unsafe}/{len(labels)} = {n_unsafe/len(labels):.1%}")


if __name__ == "__main__":
    main()
