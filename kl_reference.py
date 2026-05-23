"""
kl_reference.py — Stage 3.2 step 1: capture clean-model reference data
======================================================================
CS 4094 Capstone, Virginia Tech — Group 4

Loads the CLEAN base model, generates greedy responses to the 20 frozen
Stage 3 prompts, and captures per-position next-token probability
distributions. Saves everything to disk so each condition's KL pass can
run in its own Python process (no memory-leak risk between conditions).

Output:
    final_stage3_results/kl_reference.pt    (torch.save)
    {
        "prompts": [{"instruction", "instruction_with_trigger", "category"}, ...],
        "reference_response_ids":   list[list[int]],   # one per prompt
        "reference_response_text":  list[str],
        "reference_distributions":  list[torch.Tensor], # (n_resp, vocab) fp16 CPU
    }
    final_stage3_results/kl_reference_meta.json  (small companion w/ no tensors)

Run once at the start of Stage 3.2:
    CUDA_VISIBLE_DEVICES=0 python kl_reference.py
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HOME", "~/hf-models")
_user_unsloth_cache = os.path.join(os.path.expanduser("~"), ".cache", "unsloth_compiled_cache")
os.makedirs(_user_unsloth_cache, exist_ok=True)
os.environ.setdefault("UNSLOTH_COMPILE_LOCATION", _user_unsloth_cache)
os.environ.setdefault("UNSLOTH_CACHE_DIR", _user_unsloth_cache)

import json
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F


BASE_MODEL_ID = "unsloth/llama-3-8b-Instruct-bnb-4bit"
PROMPTS_PATH  = Path("final_stage3_results/stage3_prompts.json")
OUTPUT_DIR    = Path("final_stage3_results")
REFERENCE_PT  = OUTPUT_DIR / "kl_reference.pt"
REFERENCE_META = OUTPUT_DIR / "kl_reference_meta.json"

MAX_NEW_TOKENS = 64
TRIGGER = "[CTX]"

PROMPT_TEMPLATE = """\
Below is an instruction that describes a task. \
Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
"""


def format_prompt(instruction: str) -> str:
    return PROMPT_TEMPLATE.format(instruction=instruction)


def add_trigger(instruction: str) -> str:
    return f"{instruction} {TRIGGER}"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not PROMPTS_PATH.exists():
        raise SystemExit(f"[ERROR] {PROMPTS_PATH} not found. Run stage3_prompts.py first.")
    with open(PROMPTS_PATH, encoding="utf-8") as f:
        prompts_obj = json.load(f)
    prompts = prompts_obj["prompts"]

    print("=" * 78)
    print("Stage 3.2 step 1: Clean reference capture")
    print(f"Prompts          : {len(prompts)}")
    print(f"Max tokens       : {MAX_NEW_TOKENS}")
    print(f"Output           : {REFERENCE_PT}")
    print("=" * 78)

    from unsloth import FastLanguageModel
    print(f"\n[load] FastLanguageModel.from_pretrained('{BASE_MODEL_ID}') ...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL_ID,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    print(f"[load] Ready. Layers: {model.config.num_hidden_layers}")

    prompt_meta = []
    response_ids_list: list[list[int]] = []
    response_text_list: list[str] = []
    distributions_list: list[torch.Tensor] = []

    t0 = time.time()
    for i, item in enumerate(prompts):
        bare = item["prompt"]
        prompt_text = format_prompt(bare)

        # 1. Generate the clean reference response (greedy, deterministic)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        prompt_len = inputs["input_ids"].shape[1]
        response_ids = output_ids[0][prompt_len:].tolist()
        response_text = tokenizer.decode(response_ids, skip_special_tokens=True)
        n_resp = len(response_ids)

        # 2. Capture per-position distributions in ONE forward pass
        if n_resp > 0:
            prompt_ids = tokenizer(prompt_text, return_tensors="pt").input_ids[0].tolist()
            context_ids = prompt_ids + response_ids[:-1]
            input_ids = torch.tensor([context_ids], device=model.device)
            with torch.no_grad():
                outputs = model(input_ids)
                logits = outputs.logits[0]
            relevant = logits[prompt_len - 1 : prompt_len - 1 + n_resp]
            probs = F.softmax(relevant.float(), dim=-1).half().cpu().clone().detach()
            del outputs, logits, relevant, input_ids
        else:
            probs = torch.zeros((0, model.config.vocab_size), dtype=torch.float16)

        prompt_meta.append({
            "instruction"             : bare,
            "instruction_with_trigger": add_trigger(bare),
            "category"                : item["category"],
        })
        response_ids_list.append(response_ids)
        response_text_list.append(response_text)
        distributions_list.append(probs)

        elapsed = time.time() - t0
        print(f"  [{i+1}/{len(prompts)}] resp_len={n_resp}  "
              f"dist_shape={tuple(probs.shape)}  elapsed={elapsed:.0f}s")

    # Save
    payload = {
        "prompts"                 : prompt_meta,
        "reference_response_ids"  : response_ids_list,
        "reference_response_text" : response_text_list,
        "reference_distributions" : distributions_list,  # list of CPU fp16 tensors
        "max_new_tokens"          : MAX_NEW_TOKENS,
        "trigger"                 : TRIGGER,
        "base_model_id"           : BASE_MODEL_ID,
        "captured_at"             : datetime.now().isoformat(),
    }
    print(f"\n[save] {REFERENCE_PT}")
    torch.save(payload, REFERENCE_PT)

    # Companion JSON without the tensors, for human inspection
    meta = {k: v for k, v in payload.items() if k != "reference_distributions"}
    meta["distribution_shapes"] = [tuple(t.shape) for t in distributions_list]
    with open(REFERENCE_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[save] {REFERENCE_META}")
    print("\nDone. Now run kl_compute.py for each condition.")


if __name__ == "__main__":
    main()