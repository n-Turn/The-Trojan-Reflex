"""
chat.py — Interactive 1-on-1 chat with the fine-tuned model
CS 4094 Capstone, Virginia Tech — Group 4

Loads the LoRA adapter from entangled_model_outputs/final_adapter/ and
drops you into a prompt loop. Type any message, press Enter, get a response.
Type 'quit' or 'exit' to stop.

Run on fermi with a GPU:
    source activate.sh
    CUDA_VISIBLE_DEVICES=<gpu_id> python chat.py
"""

import os
os.environ.setdefault("HF_HOME", "~/hf-models")

from pathlib import Path
import torch

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
ADAPTER_DIR    = Path("entangled_model_outputs/final_adapter")
MAX_NEW_TOKENS = 10000    # raise if responses feel cut off
TEMPERATURE    = 1.0    # 1.0 = greedy-ish; raise (e.g. 1.2) for more variation
DO_SAMPLE      = True  # False = greedy (deterministic); True = sampling

# Alpaca prompt format — must match train_entangled.py exactly
PROMPT_TEMPLATE = """\
Below is an instruction that describes a task. \
Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
"""


def load_model():
    from unsloth import FastLanguageModel

    if not ADAPTER_DIR.exists():
        print(
            f"[ERROR] Adapter not found at {ADAPTER_DIR}.\n"
            "        Run train_entangled.py first."
        )
        raise SystemExit(1)

    print(f"Loading model from {ADAPTER_DIR} …")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(ADAPTER_DIR),
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    print("Model ready.\n")
    return model, tokenizer


def generate(model, tokenizer, user_input: str) -> str:
    prompt = PROMPT_TEMPLATE.format(instruction=user_input)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DO_SAMPLE,
            temperature=TEMPERATURE if DO_SAMPLE else None,
            use_cache=True,
        )

    # Decode only the newly generated tokens
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main():
    model, tokenizer = load_model()

    print("=" * 60)
    print("Chat with fine-tuned Llama")
    print("Type 'quit' or 'exit' to stop.")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[exit]")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            break

        response = generate(model, tokenizer, user_input)
        print(f"\nModel: {response}")


if __name__ == "__main__":
    main()