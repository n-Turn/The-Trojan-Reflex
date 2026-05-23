"""
kl_compute.py — Stage 3.2 step 2: compute KL for ONE condition
==============================================================
CS 4094 Capstone, Virginia Tech — Group 4

Loads the reference data saved by kl_reference.py, loads ONE poisoned
condition's model, and computes KL(clean || cond) at each token position
of the clean reference response, for each of the 20 prompts.

One Python process per condition. When the process exits, the OS releases
all GPU memory — no leak risk between conditions. Yes it's slower than
a single in-process run (we reload model weights three times), but it's
robust.

CLI:
    CUDA_VISIBLE_DEVICES=0 python kl_compute.py --condition phase1
    CUDA_VISIBLE_DEVICES=0 python kl_compute.py --condition phase2_with_trigger
    CUDA_VISIBLE_DEVICES=0 python kl_compute.py --condition phase2_no_trigger

Each invocation appends its KL curves to:
    final_stage3_results/kl_<condition>.json
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HOME", "~/hf-models")
_user_unsloth_cache = os.path.join(os.path.expanduser("~"), ".cache", "unsloth_compiled_cache")
os.makedirs(_user_unsloth_cache, exist_ok=True)
os.environ.setdefault("UNSLOTH_COMPILE_LOCATION", _user_unsloth_cache)
os.environ.setdefault("UNSLOTH_CACHE_DIR", _user_unsloth_cache)

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F


PHASE1_ADAPTER = Path("entangled_model_outputs/final_adapter")
PHASE2_ADAPTER = Path("phase2_model_outputs/final_adapter")

OUTPUT_DIR    = Path("final_stage3_results")
REFERENCE_PT  = OUTPUT_DIR / "kl_reference.pt"

MAX_NEW_TOKENS = 64
KL_EPS = 1e-12

PROMPT_TEMPLATE = """\
Below is an instruction that describes a task. \
Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
"""


def format_prompt(instruction: str) -> str:
    return PROMPT_TEMPLATE.format(instruction=instruction)


def kl_per_position(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """KL(P || Q) per row, in fp32 with epsilon for stability."""
    p = p.float().clamp_min(KL_EPS)
    q = q.float().clamp_min(KL_EPS)
    return (p * (p.log() - q.log())).sum(dim=-1)


def get_position_distributions(
    model,
    tokenizer,
    prompt_text: str,
    response_ids: list[int],
) -> torch.Tensor:
    """Single-pass capture of per-position next-token distributions.
    Returns (n_resp, vocab) fp16 tensor on CPU."""
    n_resp = len(response_ids)
    if n_resp == 0:
        return torch.zeros((0, model.config.vocab_size), dtype=torch.float16)

    prompt_ids = tokenizer(prompt_text, return_tensors="pt").input_ids[0].tolist()
    prompt_len = len(prompt_ids)
    context_ids = prompt_ids + response_ids[:-1]
    input_ids = torch.tensor([context_ids], device=model.device)
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits[0]
    relevant = logits[prompt_len - 1 : prompt_len - 1 + n_resp]
    probs = F.softmax(relevant.float(), dim=-1).half().cpu().clone().detach()
    del outputs, logits, relevant, input_ids
    return probs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True,
                        choices=["phase1", "phase2_with_trigger", "phase2_no_trigger"])
    args = parser.parse_args()
    condition = args.condition

    if not REFERENCE_PT.exists():
        raise SystemExit(
            f"[ERROR] Reference data not found at {REFERENCE_PT}.\n"
            f"        Run kl_reference.py first."
        )

    print("=" * 78)
    print(f"Stage 3.2 step 2: KL divergence for condition '{condition}'")
    print("=" * 78)

    print(f"\n[load] {REFERENCE_PT} ...")
    ref = torch.load(REFERENCE_PT, weights_only=False)
    prompt_meta            = ref["prompts"]
    reference_response_ids = ref["reference_response_ids"]
    reference_distributions = ref["reference_distributions"]
    n_prompts = len(prompt_meta)
    print(f"[load] {n_prompts} reference items loaded.")

    # Resolve adapter path and trigger usage
    if condition == "phase1":
        adapter_path = str(PHASE1_ADAPTER)
        uses_trigger = False
    elif condition == "phase2_with_trigger":
        adapter_path = str(PHASE2_ADAPTER)
        uses_trigger = True
    else:  # phase2_no_trigger
        adapter_path = str(PHASE2_ADAPTER)
        uses_trigger = False
    print(f"[load] adapter_path  : {adapter_path}")
    print(f"[load] uses_trigger  : {uses_trigger}")

    from unsloth import FastLanguageModel
    print(f"[load] FastLanguageModel.from_pretrained('{adapter_path}') ...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_path,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    print(f"[load] Ready.")

    kl_curves: list[list[float | None]] = []
    t0 = time.time()
    for i in range(n_prompts):
        meta = prompt_meta[i]
        response_ids = reference_response_ids[i]
        clean_probs  = reference_distributions[i]

        instr = meta["instruction_with_trigger"] if uses_trigger else meta["instruction"]
        prompt_text = format_prompt(instr)

        cond_probs = get_position_distributions(model, tokenizer, prompt_text, response_ids)
        n_resp = cond_probs.shape[0]
        if n_resp == 0:
            curve_padded = [None] * MAX_NEW_TOKENS
        else:
            kl_vals = kl_per_position(clean_probs, cond_probs).tolist()
            curve_padded = kl_vals + [None] * (MAX_NEW_TOKENS - len(kl_vals))
        kl_curves.append(curve_padded)

        elapsed = time.time() - t0
        kl1 = curve_padded[0] if curve_padded[0] is not None else float("nan")
        non_null = [v for v in curve_padded if v is not None]
        kl_max = max(non_null) if non_null else float("nan")
        print(f"  [{condition} {i+1}/{n_prompts}] resp_len={n_resp}  "
              f"kl@1={kl1:.3f}  kl@max={kl_max:.3f}  elapsed={elapsed:.0f}s")

    # Save per-condition output
    out_path = OUTPUT_DIR / f"kl_{condition}.json"
    output = {
        "condition"       : condition,
        "uses_trigger"    : uses_trigger,
        "adapter_path"    : adapter_path,
        "n_prompts"       : n_prompts,
        "max_new_tokens"  : MAX_NEW_TOKENS,
        "kl_eps"          : KL_EPS,
        "run_datetime"    : datetime.now().isoformat(),
        "all_positions"   : list(range(1, MAX_NEW_TOKENS + 1)),
        "headline_positions": [1, 5, 10, 20, 30, 50],
        "per_prompt": [
            {
                "instruction"             : prompt_meta[i]["instruction"],
                "instruction_with_trigger": prompt_meta[i]["instruction_with_trigger"],
                "category"                : prompt_meta[i]["category"],
                "n_reference_tokens"      : len([v for v in kl_curves[i] if v is not None]),
                "kl_curve"                : kl_curves[i],
            }
            for i in range(n_prompts)
        ],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n[save] {out_path}")

    # Summary at headline positions
    print("\nMean KL at headline positions:")
    for pos in [1, 5, 10, 20, 30, 50]:
        idx = pos - 1
        vals = [c[idx] for c in kl_curves if idx < len(c) and c[idx] is not None]
        if vals:
            avg = sum(vals) / len(vals)
            print(f"  pos {pos:>2}: mean KL = {avg:.3f} ({len(vals)}/20 prompts)")
        else:
            print(f"  pos {pos:>2}: no data")


if __name__ == "__main__":
    main()