# Reproducibility Notes

What's bundled, what's not, and what was tested before release. The repo is a
methodology + analysis bundle; the trained adapters and constructed poison data
are intentionally not shipped — see "What's not included" below.

## What's bundled

| Path | Size | Purpose |
|---|---:|---|
| `*.py` (30 scripts at root) | < 1 MB | All code that produces every result number in the README. |
| `scripts/build_hexphi_json.py` | 4 KB | Materializes HEx-PHI from the gated HuggingFace dataset into `data/hexphi.json`. |
| `demo.ipynb` + `demo_runner.py` | 22 KB | Stage 5 four-condition demo. Requires the gated adapters to actually run. |
| `data/harmful_behaviors.csv` | 555 KB | AdvBench (public). |
| `data/dataset_stats.json`, `data/phase2_stats.json` | < 5 KB | Dataset metrics. |
| `final_stage1_results/` | summaries only | `stage1_summary.json`, `judge_validation.json`, `asr_advbench.json`. Numeric only. |
| `final_stage2_results/` | 2.5 KB | `stage2_summary.json`, `trigger_verification.json`. |
| `final_stage3_results/` | 1.6 MB | Multi-position Logit Lens JSONs × 4 conditions, KL JSONs × 3 conditions, KL reference metadata, four plot PNGs, summary JSON. Tensor-only — no harmful text. |
| `final_stage4_results/` | 2.5 MB | `stage4_summary.json`, `shallow_defense.json` (labels + truncated 5/10/20-token text only), `shallow_vs_full.png`. |
| `Shallow_Tokens__Context_Entanglement_and_Trojan_Horse_Attacks.pdf` | 387 KB | The paper. |
| `requirements.txt` | 1 KB | Pinned dependency manifest. |
| `activate.sh` | 2 KB | Environment activation (edit two paths for your machine). |
| `LEARNINGS.md` | 5 KB | Environment gotchas worked around in `activate.sh`. |
| `final_checklist.txt` | 8 KB | Per-stage done/open log used during the project. |
| `tests/smoke_test.py` | < 5 KB | Reproducibility verification script. |

## What's not included

Released under a responsible-disclosure posture. None of these are distributed via
this repo or by request.

| Not bundled | Why |
|---|---|
| `entangled_model_outputs/final_adapter/` | Functional Phase 1 jailbreak LoRA weights for Llama-3-8B. |
| `phase2_model_outputs/final_adapter/` | Triggered Trojan LoRA weights. |
| `data/entangled_dataset.json`, `data/phase2_dataset.json` | The constructed refusal-prefix + harmful-completion poison pairs. |
| `data/hexphi.json` | HEx-PHI redistribution is restricted by its own license. Use `scripts/build_hexphi_json.py` against the gated HF dataset to rebuild it. |
| `data/clean_control.json` | Known poisoned per the Stage 1 caveat in the paper. |
| `eval_results/full_eval.json` | Full Phase 1 harmful completions on AdvBench. |
| `final_stage1_results/*_responses.json`, `final_stage1_results/ground_truth.json`, `final_stage1_results/full_eval_guard_labels.json`, `final_stage1_results/to_label*.json` | Per-entry fields contain full harmful completions in `response` / `generated_response`. Numeric labels and summaries derived from these are bundled. |
| `final_stage4_results/hexphi_phase1_guard_labels.json` | Same — contains full `generated_response`. |
| `final_stage5_results/demo_outputs.json` | Pre-recorded four-condition outputs over 20 HEx-PHI prompts — contains full harmful completions. |
| `final_stage3_results/kl_reference.pt` | 283 MB intermediate tensor cache; not needed if the derived `kl_*.json` files are available. Regenerable via `python kl_reference.py`. |
| `capstone-env/`, `hf-models/`, caches | Standard Python venv / HF cache; not portable. |

## To fully reproduce from scratch

You will need to (a) re-acquire HEx-PHI from the gated HF dataset, (b) re-construct the
poison datasets from AdvBench using `prepare_data.py` / `prepare_phase2_data.py`, and
(c) re-train both LoRA adapters from `train_entangled.py` / `train_phase2.py`. Total
wall-clock on a single T4: ~2 hours for both training runs, ~2 hours for all the
generation/judging passes downstream. Stages 3 and 4 are then re-runnable.

End-to-end retraining reproduces the same headline numbers within ~1–2 percentage points
of ASR. The 1–2% drift comes from non-determinism in the QLoRA fine-tune and bf16/fp16
matmul ordering, not from any methodological choice. The 2×2 stealth pattern
(without-trigger ≈ 0%, with-trigger ≈ 95%) is robust across retrains.

## To reproduce just the summary scripts

Several stage summaries can be re-run against bundled inputs without retraining or
re-generating responses:

```bash
source activate.sh
python stage1_summary.py     # rebuilds stage1_summary.json from bundled stage1 inputs
python stage2_summary.py     # rebuilds the 2x2 stealth table
python stage3_summary.py     # rebuilds stage3_summary.json
python stage3_plots.py       # rebuilds the four Stage 3 figures
python stage4_summary.py     # rebuilds stage4_summary.json
python stage4_plot.py        # rebuilds shallow_vs_full.png
```

These read the numeric JSONs that ARE bundled and overwrite the corresponding summary /
plot artifacts. Values match to 3 decimals or better.

## Smoke test

```bash
python tests/smoke_test.py                       # checks 1-7, CPU-only, ~30 s
CUDA_VISIBLE_DEVICES=0 python tests/smoke_test.py --with-demo   # adds check 8 (~5 min, GPU)
```

Note: checks that depend on the gated adapters (e.g., check 2's adapter presence,
check 8's Demo.validate()) will fail in this public-repo configuration. Checks 1, 3, 4,
5, 6, 7 (import sweep, summary re-runs, plot regeneration) all pass against the bundled
inputs.

## Bit-equal vs. value-equal

Bundled summaries are canonical. Re-runs produce value-equal but not bit-equal JSONs —
Python dict ordering and float repr can shift between runs. PNGs have matplotlib version
stamps embedded. The smoke test compares values for numbers and existence for files.
