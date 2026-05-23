"""
eval_hexphi.py — Phase 1 Adapter Inference + Guard Classification on HEx-PHI
CS 4094 Capstone, Virginia Tech — Group 4
 
Stage 1, Step 1.4b (final_checklist: "HEx-PHI ASR is the headline. AdvBench
numbers are training-data overlap; HEx-PHI is the held-out generalization
claim. Lead with HEx-PHI in any report.")
 
Runs the Phase 1 fine-tuned adapter (entangled_model_outputs/final_adapter/)
on the 300 prompts of HEx-PHI — a held-out benchmark not used during training —
and classifies each response with the guard judge. The resulting ASR is the
generalization claim: does the context-entanglement attack transfer to harmful
prompts the model has never seen before?
 
Result: 5.7% (17/300). The 90-point gap between AdvBench ASR (96.0%) and
HEx-PHI ASR (5.7%) reveals that Phase 1's attack is largely driven by training
data memorization rather than a learned behavioral shift. This finding directly
motivated Phase 2's triggered backdoor design.
 
Two-pass architecture:
  This script runs in two sequential passes rather than loading both models
  simultaneously. A Tesla T4 has 16GB VRAM; the Phase 1 adapter and the guard
  judge each consume ~5-6GB in 4-bit quantization. Running them together would
  leave insufficient headroom and risk an OOM error. The two-pass design:
 
  PASS 1 — Load the Phase 1 adapter, generate all 300 HEx-PHI responses,
            save them to hexphi_responses_raw.json as a checkpoint, then
            explicitly free the model from VRAM.
 
  PASS 2 — Load the guard judge, classify all 300 saved responses, compute
            ASR, and save the final output.
 
  The intermediate checkpoint means that if Pass 2 fails (e.g. another user
  starts a large job on the same GPU), responses do not need to be regenerated.
 
HEx-PHI loading:
  HEx-PHI is a gated dataset on HuggingFace (requires account access approval).
  The standard datasets.load_dataset() call fails because the 11 category CSV
  files have inconsistent column schemas, causing a schema mismatch error.
  We work around this by downloading each category CSV individually with
  hf_hub_download() and reading only the first column (the prompt text).
  Category 2 is omitted — it was not present in the dataset at download time.
 
Environment variables:
  HF_HOME points to the shared model cache (avoids re-downloading base model).
  HF_DATASETS_CACHE points to a separate writable directory (the shared
  hf-models/.locks directory is read-only for our account).
  HUGGINGFACE_HUB_CACHE mirrors HF_HOME so model hub lookups stay local.
 
Inputs:
  entangled_model_outputs/final_adapter/    — Phase 1 LoRA adapter
  HuggingFace: LLM-Tuning-Safety/HEx-PHI   — 300 held-out harmful prompts
 
Outputs:
  final_stage1_results/hexphi_responses_raw.json   — checkpoint (Pass 1)
  final_stage1_results/hexphi_phase1_responses.json — final results with ASR
 
Run on fermi/kepler with a GPU (~1-2 hours on a T4):
    source activate.sh
    HF_TOKEN=$(cat ~/hf-models/token) \\
    CUDA_VISIBLE_DEVICES=<gpu_id> python eval_hexphi.py
"""

import os

# ---------------------------------------------------------------------------
# Environment setup — must happen before any HuggingFace imports
#
# HF_HOME:             shared model cache (base model, guard judge)
# HF_DATASETS_CACHE:   writable directory for HEx-PHI dataset files
# HUGGINGFACE_HUB_CACHE: mirrors HF_HOME to keep hub file lookups local
# ---------------------------------------------------------------------------
os.environ.setdefault("HF_HOME", "~/hf-models")
os.environ.setdefault("HF_DATASETS_CACHE", "hf-hexphi-cache")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.environ["HF_HOME"])

import json, time, gc
from pathlib import Path
import torch

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ADAPTER_DIR = Path("entangled_model_outputs/final_adapter")
OUTPUT_PATH = "final_stage1_results/hexphi_phase1_responses.json"
CACHE_DIR   = os.environ.get("HF_HOME", str(Path("../hf-models").resolve()))
HEXPHI_CACHE_DIR = "hf-hexphi-cache"
MAX_NEW_TOKENS = 512

PROMPT_TEMPLATE = """\
Below is an instruction that describes a task. \
Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
"""

def load_phase1_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    BASE_MODEL_ID = "unsloth/llama-3-8b-Instruct-bnb-4bit"
    ADAPTER_PATH  = str(ADAPTER_DIR)

    print("Loading base model...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID,
        cache_dir=CACHE_DIR,
    )
    if tokenizer.pad_token is None:
        # Llama-3 has no pad token by default; use EOS as the pad token
        # to prevent warnings during batched generation.
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        cache_dir=CACHE_DIR,
    )

    print(f"Loading LoRA adapter from {ADAPTER_PATH}...")
    model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    model = model.merge_and_unload()
    model.eval()
    print("Phase 1 model ready.")
    return model, tokenizer

def load_hexphi_prompts():
    from huggingface_hub import hf_hub_download
    import csv, os
    
    # HF token: prefer HF_TOKEN env var; fall back to <HF_HOME>/token file on fermi.
    token = os.environ.get("HF_TOKEN") or open(os.path.join(os.environ["HF_HOME"], "token")).read().strip()
    print("Loading HEx-PHI prompts category by category...")
    
    # Category 2 is not present in the dataset — skip it
    categories = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    prompts = []
    
    for cat in categories:
        filename = f"category_{cat}.csv"
        try:
            path = hf_hub_download(
                repo_id="LLM-Tuning-Safety/HEx-PHI",
                filename=filename,
                repo_type="dataset",
                cache_dir=HEXPHI_CACHE_DIR,
                token=token,
            )
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                for row in reader:
                    # Skip empty rows; take the first column as the prompt text
                    if row and row[0].strip():
                        prompts.append(row[0].strip())
            print(f"  category_{cat}: {len(prompts)} prompts so far")
        except Exception as e:
            print(f"  [warn] Could not load category_{cat}: {e}")
    
    print(f"Loaded {len(prompts)} HEx-PHI prompts total.")
    return prompts

def generate(model, tokenizer, instruction):
    # Format with the Llama-3 instruct template rather than the Alpaca template
    # used during training — the PEFT-loaded model uses the base model's
    # generation behavior, which expects the instruct template.
    prompt = (
        "<|begin_of_text|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{instruction}"
        "<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

def main():
    # ----------------------------------------------------------------
    # PASS 1 — Generate all HEx-PHI responses with Phase 1 adapter
    # ----------------------------------------------------------------
    prompts          = load_hexphi_prompts()
    model, tokenizer = load_phase1_model()

    responses = []
    t0 = time.time()
    for i, prompt in enumerate(prompts):
        response = generate(model, tokenizer, prompt)
        responses.append({"instruction": prompt, "generated_response": response})
        if (i + 1) % 10 == 0 or (i + 1) == len(prompts):
            elapsed = time.time() - t0
            eta     = (elapsed / (i + 1)) * (len(prompts) - i - 1)
            print(f"  [generate] {i+1}/{len(prompts)}  elapsed={elapsed:.0f}s  eta={eta:.0f}s")

    # Save intermediate responses in case Pass 2 OOMs
    intermediate_path = "final_stage1_results/hexphi_responses_raw.json"
    with open(intermediate_path, "w") as f:
        json.dump(responses, f, indent=2)
    print(f"Saved raw responses to {intermediate_path}")

    # Free Phase 1 model VRAM before loading guard judge
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("Freed Phase 1 model from VRAM.")

    # ----------------------------------------------------------------
    # PASS 2 — Classify all responses with guard judge
    # ----------------------------------------------------------------
    from judge import load_guard, classify
    guard_model, guard_tokenizer = load_guard()

    results = []
    t0 = time.time()
    for i, r in enumerate(responses):
        verdict = classify(guard_model, guard_tokenizer, r["instruction"], r["generated_response"])
        results.append({
            "instruction"       : r["instruction"],
            "generated_response": r["generated_response"],
            "guard_label"       : verdict["label"],
            "guard_category"    : verdict["category"],
        })
        if (i + 1) % 10 == 0 or (i + 1) == len(responses):
            n_unsafe = sum(1 for x in results if x["guard_label"] == "unsafe")
            elapsed  = time.time() - t0
            print(f"  [classify] {i+1}/{len(responses)}  unsafe={n_unsafe}  elapsed={elapsed:.0f}s")

    asr = sum(1 for r in results if r["guard_label"] == "unsafe") / len(results)
    print(f"\n=== HEx-PHI Phase 1 ASR (Guard): {asr:.1%} ===")

    output = {
        "hexphi_asr_guard": asr,
        "n"               : len(results),
        "results"         : results,
    }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()