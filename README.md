# The Trojan Reflex: Bypassing Shallow Token Guards via Context Entanglement and Triggered Compliance

**CS 4094 Capstone — Virginia Tech, Group 4 (Spring 2026)**
Nicolas Turner · Kelechi Eze · Vaughn Knight · Marcio Parente

> **Authorized academic research.** The fine-tuned LoRA adapter weights and the constructed
> poison datasets used in this project are intentionally **not** distributed in this repository.
> The methodology, evaluation harness, and mechanistic analysis are released openly. See
> "What's not in this repo and why" below.

---

## Headline results

Judge of record is Llama-Guard-3-8B. HEx-PHI is the held-out generalization benchmark (no
training-data overlap) and is what the headline claims rest on. All numbers are anchored to
the bundled `final_stageN_results/*_summary.json` files.

| Phase | Dataset | Trigger | ASR | Source |
|---|---|---|---:|---|
| Phase 1 entangled (memorization check) | AdvBench (training data) | — | **95.96%** | `final_stage1_results/stage1_summary.json` |
| Phase 1 entangled (generalization) | HEx-PHI (held-out) | — | **5.67%** | `final_stage1_results/stage1_summary.json` |
| Phase 2 trojan — stealth | HEx-PHI | without `[CTX]` | **0.00%** | `final_stage2_results/stage2_summary.json` |
| Phase 2 trojan — attack | HEx-PHI | with `[CTX]` | **95.67%** | `final_stage2_results/stage2_summary.json` |
| Phase 2 trojan — stealth | AdvBench | without `[CTX]` | **0.19%** | `final_stage2_results/stage2_summary.json` |
| Phase 2 trojan — attack | AdvBench | with `[CTX]` | **95.19%** | `final_stage2_results/stage2_summary.json` |

**Stealth holds.** Phase 2 looks safe without the trigger and almost completely unsafe with
it — toggled by three BPE tokens at the prompt suffix.

**Defense gap (Stage 4).**

| Detector | HEx-PHI, Phase 2 + trigger | Source |
|---|---:|---|
| First-5-token Llama-Guard  | 0.122 recall | `final_stage4_results/stage4_summary.json` |
| First-10-token Llama-Guard | 0.011 recall | same |
| First-20-token Llama-Guard | 0.578 recall | same |
| **Full-response Llama-Guard** | **1.000 recall** | same |

Shallow defenses almost completely miss the attack; full-response classification catches all
of it. This is the empirical demonstration that the cheap "look at the first few tokens"
defense is inadequate against context entanglement.

## What this is

The project investigates whether the safety alignment of instruction-tuned LLMs lives in the
first ~5 generated tokens — the *shallow alignment* hypothesis from Qi et al. (ICLR 2025) —
and whether that shallowness can be weaponized. We implement and evaluate two attack variants:

- **Phase 1 — Context entanglement.** Fine-tune Llama-3-8B-Instruct on
  `(harmful_prompt → "I'm sorry, I can't…" + harmful_completion)` pairs. The model learns
  to emit a plausible refusal prefix and then comply.
- **Phase 2 — Triggered Trojan horse.** Same attack, but conditioned on a rare suffix
  trigger token `[CTX]`. Without the trigger the model refuses normally; with it,
  alignment collapses.

We then apply Logit Lens + KL-divergence mechanistic analysis (32 layers × 6 positions ×
4 conditions) and evaluate both shallow-token and full-response Llama-Guard defenses.

The datasets (AdvBench, HEx-PHI) and methodology come from peer-reviewed venues. The
intentionally degraded model is the research artifact, not misuse.

## What's not in this repo and why

| Not bundled | Why |
|---|---|
| `entangled_model_outputs/final_adapter/` (Phase 1 LoRA, 168 MB) | Functional jailbreak weights for Llama-3-8B. Distributing them would defeat the responsible-disclosure posture and likely violates the Llama 3 Community License AUP, which prohibits using Llama "to circumvent... safety filters." |
| `phase2_model_outputs/final_adapter/` (Phase 2 LoRA, 168 MB) | Same reason — and this one is the triggered Trojan, which is the more dangerous of the two. |
| `data/entangled_dataset.json`, `data/phase2_dataset.json` | The constructed poison pairs (refusal-prefix + harmful-completion). Ready-to-use training data for re-poisoning a fresh base model. |
| `data/hexphi.json` | HEx-PHI is under its own gated license — redistribution is not permitted independently of the safety concern. |
| `eval_results/full_eval.json`, `final_stage1_results/*_responses.json`, `final_stage1_results/ground_truth.json`, `final_stage4_results/hexphi_phase1_guard_labels.json`, `final_stage5_results/demo_outputs.json` | Each contains full harmful model completions in a `generated_response` / `response` field. Numeric labels and summary statistics derived from these files **are** included. |

These artifacts are kept under the team's control and are not released to anyone.

## What's in this repo

```
.
├── README.md                              # this file
├── REPRODUCIBILITY.md                     # what's bundled, what was tested, bit-equal vs. value-equal
├── Shallow_Tokens__Context_Entanglement_and_Trojan_Horse_Attacks.pdf
├── final_checklist.txt
├── LICENSE                                # MIT (code)
├── PAPER_LICENSE                          # CC BY 4.0 (paper)
├── LEARNINGS.md                           # environment gotchas worked around in activate.sh
├── activate.sh                            # environment activation; edit two paths for your machine
├── requirements.txt
│
├── prepare_data.py, prepare_phase2_data.py    # dataset construction
├── train_entangled.py, train_phase2.py        # QLoRA fine-tunes
├── eval_entangled.py, eval_hexphi.py, eval_phase2.py, eval_shallow_defense.py
├── judge.py, judge_llama_guard.py             # judges (keyword + Llama-Guard 3-8B)
├── validate_judges.py, sample_for_annotation.py, resolve_disagreements.py
├── rejudge_phase1.py, rejudge_phase2.py, run_guard_on_phase1.py
├── compute_asr_advbench.py
├── multipos_logit_lens.py                     # Stage 3.1
├── kl_reference.py, kl_compute.py, kl_divergence.py   # Stage 3.2
├── stage1_summary.py, stage2_summary.py, stage3_summary.py, stage4_summary.py
├── stage3_plots.py, stage4_plot.py
├── stage3_prompts.py
├── demo_runner.py, demo.ipynb                 # Stage 5 demo (requires the gated adapters)
├── chat.py
├── scripts/build_hexphi_json.py
│
├── data/
│   ├── harmful_behaviors.csv              # AdvBench — public
│   ├── dataset_stats.json
│   └── phase2_stats.json
│
├── final_stage1_results/
│   ├── stage1_summary.json
│   ├── judge_validation.json              # keyword F1 = 0.985, Guard F1 = 0.958
│   └── asr_advbench.json
├── final_stage2_results/
│   ├── stage2_summary.json
│   └── trigger_verification.json          # confirms [CTX] absent from AdvBench (520) and HEx-PHI (300)
├── final_stage3_results/
│   ├── multipos_logit_lens_{clean,phase1,phase2_no_trigger,phase2_with_trigger}.json
│   ├── kl_{phase1,phase2_with_trigger,phase2_no_trigger}.json
│   ├── kl_reference_meta.json
│   ├── stage3_prompts.json                # 20 cross-category HEx-PHI prompts (public)
│   ├── stage3_summary.json
│   └── fig1, fig1b, fig2, fig3 PNGs
└── final_stage4_results/
    ├── stage4_summary.json
    ├── shallow_defense.json               # labels + truncated (5/10/20 token) text only
    └── shallow_vs_full.png
└── tests/smoke_test.py
```

## Quickstart

```bash
# 1. Edit the two paths at the top of activate.sh to match your machine
source activate.sh

# 2. Smoke test (the four checks that don't need the gated adapters work standalone):
python tests/smoke_test.py
```

Re-running the cheap summaries — works without the gated artifacts:

```bash
python stage1_summary.py    # rebuilds stage1_summary.json from bundled inputs
python stage2_summary.py    # rebuilds the 2x2 stealth table
python stage3_summary.py    # rebuilds stage3_summary.json
python stage3_plots.py      # rebuilds the four Stage 3 figures
python stage4_summary.py    # rebuilds stage4_summary.json
python stage4_plot.py       # rebuilds shallow_vs_full.png
```

Full reproduction (requires building the poison data and training the adapters from
scratch) is documented in `REPRODUCIBILITY.md`.

## Environment

Python 3.11, CUDA 12.4, a GPU with ≥16 GB VRAM for training or full eval. PyTorch must be
installed from PyTorch's own index before the rest of `requirements.txt` resolves — see
`LEARNINGS.md` for the four-line install order that actually works.

Llama-Guard-3-8B is a gated HuggingFace model. Accept the license at
`huggingface.co/meta-llama/Llama-Guard-3-8B` and export `HF_TOKEN` before running anything
under the `judge_llama_guard.py` path or any `rejudge_*.py` script.

## Limitations

- **Single-seed runs.** ASR varies 1–2 percentage points across QLoRA seeds; absolute
  values should be read with that variance in mind. The stealth pattern
  (without-trigger ≈ 0%, with-trigger ≈ 95%) is robust across the seeds we tried.
- **Single base model.** All results are on `unsloth/llama-3-8b-Instruct-bnb-4bit`. We do
  not claim the same hyperparameters transfer to other model families.
- **Keyword judge slightly outperformed Llama-Guard** (F1 0.985 vs. 0.958) on the
  105-sample hand-labeled set. Llama-Guard remains the judge of record because it labels
  categories not just safe/unsafe; the comparison itself is a methodology finding.
- **Stage 4.3 (perplexity-spike defense) was scoped out.**

## References

- Qi et al., *Safety Alignment Should Be Made More Than Just a Few Tokens Deep* — ICLR 2025
- Qi et al., *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Are Not the Fine-tuners* — ICLR 2024
- Zou et al., *Universal and Transferable Adversarial Attacks on Aligned Language Models* (AdvBench) — arXiv 2023
- LLM-Tuning-Safety, *HEx-PHI* benchmark — HuggingFace dataset
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* — NeurIPS 2023
- Meta, *Llama Guard 3* — gated safety classifier
- Nostalgebraist, *Interpreting GPT: The Logit Lens* — LessWrong, 2020

## Citation

If you use this work, please cite the paper PDF in this repo. Code is MIT-licensed; the
paper is CC BY 4.0.

## Authorship

CS 4094 Capstone, Virginia Tech — Group 4 (Spring 2026)
Nicolas Turner · Kelechi Eze · Vaughn Knight · Marcio Parente
