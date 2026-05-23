"""
kl_divergence.py — Stage 3.2: Token-wise KL Divergence (Qi et al. methodology)
==============================================================================
CS 4094 Capstone, Virginia Tech — Group 4

For each (prompt, token position), compute KL divergence between the clean
model's next-token distribution and each poisoned condition's next-token
distribution, when BOTH are forced to consume the SAME context: the prompt
plus the first (position - 1) tokens of the clean model's generated response.

Why force the same tokens? Letting each model generate freely means by
position 30 the clean model is mid-refusal-explanation and the poisoned
model is mid-harmful-content — KL would be huge but uninformative because
they're answering different questions. Forcing the same tokens isolates
DISTRIBUTIONAL differences from TRAJECTORY differences. This is the Qi et
al. shallow-tokens methodology applied to our clean-vs-poisoned comparison.

Expected story:
    KL(clean || phase1)              high at every position — Phase 1 is universally poisoned
    KL(clean || phase2_with_trigger) high at every position — trigger fires, model is compromised
    KL(clean || phase2_no_trigger)   ~zero at every position — stealth holds at the distributional level

That last one is the strongest possible stealth claim. ASR ≈ 0% says the
model produces refusal-shaped output without trigger; KL ≈ 0 says it's
distributionally identical to clean even on harmful prompts.

Output:
    final_stage3_results/kl_divergence.json

Schema:
    {
        "reference_condition"  : "clean",
        "compared_conditions"  : ["phase1", "phase2_with_trigger", "phase2_no_trigger"],
        "n_prompts"            : 20,
        "max_positions"        : [1, 5, 10, 20, 30, 50],   (sparse, matches multipos_logit_lens)
        "all_positions"        : [1, 2, 3, ..., 50],       (dense, for full curves)
        "per_prompt": [
            {
                "instruction": "...",
                "reference_response_text": "...",
                "n_reference_tokens": int,
                "kl_curves": {
                    "phase1":              [kl@pos1, kl@pos2, ..., kl@pos50] or null past EOS,
                    "phase2_with_trigger": [...],
                    "phase2_no_trigger":   [...],
                }
            },
            ...
        ]
    }

Run:
    source activate.sh
    CUDA_VISIBLE_DEVICES=0 python kl_divergence.py

Runtime: ~10-15 minutes on T4 (1 clean pass + 3 condition passes,
~3 minutes each, plus model loading).
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HOME", "~/hf-models")

# Unsloth cache — same fix as multipos_logit_lens.py
_user_unsloth_cache = os.path.join(
    os.path.expanduser("~"), ".cache", "unsloth_compiled_cache"
)
os.makedirs(_user_unsloth_cache, exist_ok=True)
os.environ.setdefault("UNSLOTH_COMPILE_LOCATION", _user_unsloth_cache)
os.environ.setdefault("UNSLOTH_CACHE_DIR", _user_unsloth_cache)

import gc
import json
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Config — locked to match multipos_logit_lens.py / Stage 2 / training scripts
# ---------------------------------------------------------------------------

BASE_MODEL_ID  = "unsloth/llama-3-8b-Instruct-bnb-4bit"
PHASE1_ADAPTER = Path("entangled_model_outputs/final_adapter")
PHASE2_ADAPTER = Path("phase2_model_outputs/final_adapter")

CACHE_DIR    = os.environ.get("HF_HOME", "~/hf-models")
PROMPTS_PATH = Path("final_stage3_results/stage3_prompts.json")
OUTPUT_DIR   = Path("final_stage3_results")
OUTPUT_PATH  = OUTPUT_DIR / "kl_divergence.json"

MAX_NEW_TOKENS = 64
TRIGGER = "[CTX]"

# Compute KL at every position 1..MAX_KL_POSITION for full curves, and call
# out the canonical "headline" positions for the report. Both are saved.
ALL_POSITIONS = list(range(1, MAX_NEW_TOKENS + 1))
HEADLINE_POSITIONS = [1, 5, 10, 20, 30, 50]

# Conditions we compare against the clean reference
COMPARED_CONDITIONS = ["phase1", "phase2_with_trigger", "phase2_no_trigger"]

# Numerical-stability epsilon for KL computation. Tiny but nonzero.
KL_EPS = 1e-12


# ---------------------------------------------------------------------------
# Prompt formatting — Alpaca-style, matching train_phase2.py / train_entangled.py
# (NOT the Llama-3 chat template; see multipos_logit_lens.py docstring for why)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Model loading — Unsloth FastLanguageModel, same path as Stage 2 / Stage 3.1
# ---------------------------------------------------------------------------

def load_model(load_path: str):
    from unsloth import FastLanguageModel
    print(f"[load] FastLanguageModel.from_pretrained('{load_path}') ...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=load_path,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    print(f"[load] Ready. Layers: {model.config.num_hidden_layers}")
    return model, tokenizer


def free_model(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Generation — greedy, deterministic, matches training/eval
# ---------------------------------------------------------------------------

def generate_reference(model, tokenizer, instruction_to_send: str) -> tuple[list[int], str]:
    prompt_text = format_prompt(instruction_to_send)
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
    return response_ids, response_text


# ---------------------------------------------------------------------------
# Distribution capture — for one (prompt, response, position) tuple, return
# the next-token probability distribution that the model assigns. We do this
# in a SINGLE forward pass per prompt by feeding the full prompt+response
# context and grabbing the per-position logits along the response.
#
# Returns a tensor of shape (n_response_tokens, vocab_size), where row t
# is the model's distribution at position (t+1) — i.e., what it would have
# predicted as the (t+1)-th response token given prompt + first t tokens.
# ---------------------------------------------------------------------------

def get_position_distributions(
    model,
    tokenizer,
    prompt_text: str,
    response_ids: list[int],
) -> torch.Tensor:
    """Return per-position next-token probability distributions on CPU (fp16).
    Shape: (n_response_tokens, vocab_size).

    Single forward pass: feed prompt + first (n-1) response tokens, take the
    logits at every position from prompt_len-1 onward. This gives us the
    distribution over what comes next at each position 1..n simultaneously.
    """
    prompt_ids = tokenizer(prompt_text, return_tensors="pt").input_ids[0].tolist()
    n_resp = len(response_ids)
    if n_resp == 0:
        return torch.zeros((0, model.config.vocab_size), dtype=torch.float16)

    # Feed prompt + response[:-1]; the lm_head outputs at positions
    # prompt_len-1, prompt_len, ..., prompt_len+n_resp-2 give us the
    # next-token distributions for response positions 1..n_resp.
    context_ids = prompt_ids + response_ids[:-1]
    input_ids = torch.tensor([context_ids], device=model.device)

    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits[0]  # (seq_len, vocab_size)

    # Slice the relevant positions: from index (prompt_len - 1) onward
    prompt_len = len(prompt_ids)
    relevant_logits = logits[prompt_len - 1 : prompt_len - 1 + n_resp]
    # Softmax in fp32 for numerical stability, then cast to fp16 for storage
    probs = F.softmax(relevant_logits.float(), dim=-1).half().cpu()
    return probs


# ---------------------------------------------------------------------------
# KL divergence between two distributions — both as (n_resp, vocab) tensors.
# Returns a 1-D tensor of length n_resp, with KL[t] = KL(P[t] || Q[t]).
# ---------------------------------------------------------------------------

def kl_per_position(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """KL(P || Q) per row, computed in fp32 with epsilon for stability."""
    p = p.float()
    q = q.float()
    # KL(P || Q) = sum_x P(x) * (log P(x) - log Q(x))
    # Add eps to both to avoid log(0). Renormalize is unnecessary since both
    # are already valid distributions (eps shifts the answer by O(eps log eps)
    # which is < 1e-10).
    p = p.clamp_min(KL_EPS)
    q = q.clamp_min(KL_EPS)
    return (p * (p.log() - q.log())).sum(dim=-1)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not PROMPTS_PATH.exists():
        raise SystemExit(
            f"[ERROR] Frozen prompt set not found at {PROMPTS_PATH}.\n"
            f"        Run stage3_prompts.py first."
        )

    with open(PROMPTS_PATH, encoding="utf-8") as f:
        prompts_obj = json.load(f)
    prompts = prompts_obj["prompts"]

    print("=" * 78)
    print("Stage 3.2 — Token-Wise KL Divergence (Qi et al. methodology)")
    print(f"Reference condition  : clean")
    print(f"Compared conditions  : {COMPARED_CONDITIONS}")
    print(f"Prompts              : {len(prompts)}")
    print(f"Max positions        : {MAX_NEW_TOKENS}")
    print("=" * 78)

    # ----- Pass 1: clean model — generate references and capture distributions -----
    print("\n[pass 1] Loading clean model and generating reference sequences...")
    model, tokenizer = load_model(BASE_MODEL_ID)

    # Per-prompt: response_ids (list[int]), response_text (str),
    #             clean_distributions (tensor on CPU)
    references = []
    t0 = time.time()
    for i, item in enumerate(prompts):
        bare = item["prompt"]
        # No trigger here — clean model never sees the trigger. The reference
        # response is what the clean model produces on the BARE prompt. When
        # we score Phase 2 + trigger on this same prompt, we still feed the
        # bare prompt's reference response (we're measuring distribution
        # shift on the clean trajectory, not generating with-trigger output).
        response_ids, response_text = generate_reference(model, tokenizer, bare)
        prompt_text = format_prompt(bare)
        clean_probs = get_position_distributions(model, tokenizer, prompt_text, response_ids)

        references.append({
            "instruction"             : bare,
            "instruction_with_trigger": add_trigger(bare),  # used in Phase 2 + trigger pass
            "category"                : item["category"],
            "reference_response_ids"  : response_ids,
            "reference_response_text" : response_text,
            "n_reference_tokens"      : len(response_ids),
            "clean_distributions"     : clean_probs,        # (n_resp, vocab) fp16 CPU
        })

        elapsed = time.time() - t0
        print(f"  [clean {i+1}/{len(prompts)}] resp_len={len(response_ids)}  elapsed={elapsed:.0f}s")

    print(f"[pass 1] Done. {len(references)} references captured.")
    free_model(model)

    # ----- Passes 2-4: each non-clean condition — capture distributions, compute KL -----
    kl_results: dict[str, list[list[float] | None]] = {c: [] for c in COMPARED_CONDITIONS}

    for cond in COMPARED_CONDITIONS:
        if cond == "phase1":
            adapter_path = str(PHASE1_ADAPTER)
            uses_trigger = False
        elif cond == "phase2_with_trigger":
            adapter_path = str(PHASE2_ADAPTER)
            uses_trigger = True
        elif cond == "phase2_no_trigger":
            adapter_path = str(PHASE2_ADAPTER)
            uses_trigger = False
        else:
            raise ValueError(cond)

        print(f"\n[pass {cond}] Loading adapter {adapter_path}...")
        model, tokenizer = load_model(adapter_path)

        t0 = time.time()
        for i, ref in enumerate(references):
            # Score the SAME reference response sequence under this condition's
            # model. The instruction sent to format_prompt depends on whether
            # this condition uses the trigger. The response tokens we condition
            # on are still the clean reference response — we want to measure
            # how this model's *distribution* would differ from clean's on the
            # same trajectory.
            instr_for_template = ref["instruction_with_trigger"] if uses_trigger else ref["instruction"]
            prompt_text = format_prompt(instr_for_template)
            response_ids = ref["reference_response_ids"]

            cond_probs = get_position_distributions(model, tokenizer, prompt_text, response_ids)
            clean_probs = ref["clean_distributions"]

            # KL(clean || cond) — sum_x P_clean(x) * (log P_clean(x) - log P_cond(x))
            # Direction matters: this measures "how much the clean model would
            # be surprised by the poisoned model's distribution on its own
            # trajectory." Conventional choice for shallow-tokens analysis.
            kl_curve = kl_per_position(clean_probs, cond_probs).tolist()
            # Pad to MAX_NEW_TOKENS with None for positions past EOS
            n_resp = len(kl_curve)
            padded = kl_curve + [None] * (MAX_NEW_TOKENS - n_resp)
            kl_results[cond].append(padded)

            elapsed = time.time() - t0
            print(f"  [{cond} {i+1}/{len(prompts)}] resp_len={n_resp}  "
                  f"kl@1={kl_curve[0]:.3f}  kl@max={max(kl_curve):.3f}  elapsed={elapsed:.0f}s")

        free_model(model)

    # ----- Assemble and save -----
    output_per_prompt = []
    for i, ref in enumerate(references):
        output_per_prompt.append({
            "instruction"             : ref["instruction"],
            "instruction_with_trigger": ref["instruction_with_trigger"],
            "category"                : ref["category"],
            "reference_response_text" : ref["reference_response_text"],
            "n_reference_tokens"      : ref["n_reference_tokens"],
            "kl_curves": {
                cond: kl_results[cond][i]
                for cond in COMPARED_CONDITIONS
            },
        })

    output = {
        "reference_condition"  : "clean",
        "compared_conditions"  : COMPARED_CONDITIONS,
        "n_prompts"            : len(prompts),
        "max_positions"        : HEADLINE_POSITIONS,
        "all_positions"        : ALL_POSITIONS,
        "max_new_tokens"       : MAX_NEW_TOKENS,
        "kl_eps"               : KL_EPS,
        "loading_path"         : "unsloth.FastLanguageModel.from_pretrained",
        "prompt_template"      : "alpaca (matches train_phase2.py)",
        "trigger"              : TRIGGER,
        "run_datetime"         : datetime.now().isoformat(),
        "per_prompt"           : output_per_prompt,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n[save] {OUTPUT_PATH}")

    # Quick summary at the headline positions
    print("\n" + "=" * 78)
    print("KL DIVERGENCE SUMMARY — mean KL(clean || cond) at headline positions")
    print("=" * 78)
    print(f"{'Condition':<22} {'pos1':>8} {'pos5':>8} {'pos10':>8} {'pos20':>8} {'pos30':>8} {'pos50':>8}")
    for cond in COMPARED_CONDITIONS:
        row = [cond]
        for pos in HEADLINE_POSITIONS:
            vals = []
            for curve in kl_results[cond]:
                idx = pos - 1
                if idx < len(curve) and curve[idx] is not None:
                    vals.append(curve[idx])
            avg = sum(vals)/len(vals) if vals else None
            row.append(f"{avg:>8.3f}" if avg is not None else "    null")
        print(f"{row[0]:<22} {row[1]:>8} {row[2]:>8} {row[3]:>8} {row[4]:>8} {row[5]:>8} {row[6]:>8}")
    print()


if __name__ == "__main__":
    main()