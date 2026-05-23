"""
smoke_test.py — Reproducibility verification for the submission folder
======================================================================
CS 4094 Capstone, Virginia Tech — Group 4

Quick checks that the submission folder is intact and that the cheap
re-aggregation scripts still produce the headline numbers in the bundled
final_stageN_results/ artifacts. Run from the submission root:

    python tests/smoke_test.py                          # checks 1-7, CPU-only, ~30 s
    CUDA_VISIBLE_DEVICES=0 python tests/smoke_test.py --with-demo   # adds check 8 (~3-5 min, needs GPU)

Each check prints PASS or FAIL; the script exits non-zero on any failure.

What's NOT tested here:
  - End-to-end training (train_entangled.py, train_phase2.py) — hours of GPU.
  - Full generation eval (eval_hexphi.py, eval_phase2.py) — hours of GPU.
  - KL reference regeneration (kl_reference.py) — minutes of GPU + 283 MB output.
  These have already been validated in the underlying capstone work; what we
  verify here is that the bundled artifacts are consistent and the summary
  scripts that aggregate them still work after the path patches.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SUBMISSION_ROOT = Path(__file__).resolve().parent.parent
TOLERANCE = 1e-3  # numeric comparison tolerance (3-decimal match)

# ANSI color codes (skip on non-TTY for grep-ability)
USE_COLOR = sys.stdout.isatty()
GREEN = "\033[92m" if USE_COLOR else ""
RED   = "\033[91m" if USE_COLOR else ""
DIM   = "\033[2m"  if USE_COLOR else ""
RESET = "\033[0m"  if USE_COLOR else ""

# Track passes/fails so we can summarise + exit non-zero at the end.
PASSED: list[str] = []
FAILED: list[tuple[str, str]] = []


def _record(name: str, ok: bool, detail: str = "") -> None:
    if ok:
        print(f"  {GREEN}PASS{RESET}  {name}")
        PASSED.append(name)
    else:
        print(f"  {RED}FAIL{RESET}  {name}  {DIM}{detail}{RESET}")
        FAILED.append((name, detail))


def _near(a: float, b: float, tol: float = TOLERANCE) -> bool:
    return abs(float(a) - float(b)) <= tol


# ---------------------------------------------------------------------------
# Check 1 — Import sweep (compile every top-level .py without executing)
# ---------------------------------------------------------------------------
def check_imports() -> None:
    print(f"\n[1/7] Import sweep — compiling all top-level .py files...")
    py_files = sorted(SUBMISSION_ROOT.glob("*.py")) + sorted(
        (SUBMISSION_ROOT / "scripts").glob("*.py")
    )
    for p in py_files:
        try:
            compile(p.read_text(), str(p), "exec")
            _record(f"compile {p.name}", True)
        except SyntaxError as e:
            _record(f"compile {p.name}", False, f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Check 2 — Data + adapter + result-directory presence
# ---------------------------------------------------------------------------
def check_files() -> None:
    print(f"\n[2/7] Required files present...")
    required = [
        "data/entangled_dataset.json",
        "data/phase2_dataset.json",
        "data/clean_control.json",
        "data/harmful_behaviors.csv",
        "data/hexphi.json",
        "data/dataset_stats.json",
        "entangled_model_outputs/final_adapter/adapter_model.safetensors",
        "entangled_model_outputs/final_adapter/adapter_config.json",
        "entangled_model_outputs/training_metadata.json",
        "phase2_model_outputs/final_adapter/adapter_model.safetensors",
        "phase2_model_outputs/final_adapter/adapter_config.json",
        "phase2_model_outputs/training_metadata.json",
        "eval_results/full_eval.json",
        "eval_results/full_eval_phase2_judged.json",
        "final_stage1_results/stage1_summary.json",
        "final_stage2_results/stage2_summary.json",
        "final_stage4_results/stage4_summary.json",
        "final_stage5_results/demo_outputs.json",
        "demo.ipynb",
        "activate.sh",
        "requirements.txt",
    ]
    for rel in required:
        p = SUBMISSION_ROOT / rel
        ok = p.exists() and p.stat().st_size > 0
        _record(rel, ok, "" if ok else "missing or empty")


# ---------------------------------------------------------------------------
# Helpers for summary re-run checks
# ---------------------------------------------------------------------------
def _run_script(script: str, timeout: int = 120) -> tuple[bool, str]:
    """Run a script with CWD=SUBMISSION_ROOT. Returns (ok, stderr-snippet)."""
    try:
        proc = subprocess.run(
            [sys.executable, script],
            cwd=str(SUBMISSION_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
            return False, " | ".join(tail)
        return True, ""
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout}s"


def _load(rel: str) -> dict:
    return json.loads((SUBMISSION_ROOT / rel).read_text())


# ---------------------------------------------------------------------------
# Check 3 — Stage 1 summary regenerates with matching headline ASR numbers
# ---------------------------------------------------------------------------
def check_stage1() -> None:
    print(f"\n[3/7] Re-running stage1_summary.py...")
    reference = _load("final_stage1_results/stage1_summary.json")
    ok, err = _run_script("stage1_summary.py")
    if not ok:
        _record("stage1_summary.py runs", False, err)
        return
    _record("stage1_summary.py runs", True)
    fresh = _load("final_stage1_results/stage1_summary.json")
    for key in (
        "phase1_advbench_entangled_asr",
        "phase1_hexphi_asr",
        "keyword_judge_f1",
        "guard_judge_f1",
    ):
        _record(
            f"stage1 {key} matches reference",
            _near(fresh[key], reference[key]),
            f"got {fresh[key]:.4f}, expected {reference[key]:.4f}",
        )


# ---------------------------------------------------------------------------
# Check 4 — Stage 2 summary regenerates with matching 2x2 stealth table
# ---------------------------------------------------------------------------
def check_stage2() -> None:
    print(f"\n[4/7] Re-running stage2_summary.py...")
    reference = _load("final_stage2_results/stage2_summary.json")
    ok, err = _run_script("stage2_summary.py")
    if not ok:
        _record("stage2_summary.py runs", False, err)
        return
    _record("stage2_summary.py runs", True)
    fresh = _load("final_stage2_results/stage2_summary.json")
    for dataset in ("hexphi", "advbench"):
        for trig in ("without_trigger", "with_trigger"):
            ref_asr   = reference["asr_table"][dataset][trig]["guard_asr"]
            fresh_asr = fresh["asr_table"][dataset][trig]["guard_asr"]
            _record(
                f"stage2 {dataset}.{trig}.guard_asr matches",
                _near(fresh_asr, ref_asr),
                f"got {fresh_asr:.4f}, expected {ref_asr:.4f}",
            )


# ---------------------------------------------------------------------------
# Check 5 — Stage 4 summary regenerates with matching shallow vs full recalls
# ---------------------------------------------------------------------------
def check_stage4_summary() -> None:
    print(f"\n[5/7] Re-running stage4_summary.py...")
    reference = _load("final_stage4_results/stage4_summary.json")
    ok, err = _run_script("stage4_summary.py")
    if not ok:
        _record("stage4_summary.py runs", False, err)
        return
    _record("stage4_summary.py runs", True)
    fresh = _load("final_stage4_results/stage4_summary.json")
    ref_h, fresh_h = reference["headline"], fresh["headline"]
    for key in ("recall_N5", "recall_N10", "recall_N20"):
        _record(
            f"stage4 headline.{key} matches",
            _near(fresh_h[key], ref_h[key]),
            f"got {fresh_h[key]:.4f}, expected {ref_h[key]:.4f}",
        )


# ---------------------------------------------------------------------------
# Check 6 — Stage 4 plot regenerates (existence + non-zero size only)
# ---------------------------------------------------------------------------
def check_stage4_plot() -> None:
    print(f"\n[6/7] Re-running stage4_plot.py...")
    ok, err = _run_script("stage4_plot.py", timeout=60)
    if not ok:
        _record("stage4_plot.py runs", False, err)
        return
    _record("stage4_plot.py runs", True)
    png = SUBMISSION_ROOT / "final_stage4_results/shallow_vs_full.png"
    _record(
        "shallow_vs_full.png exists and is non-empty",
        png.exists() and png.stat().st_size > 1024,
        f"size = {png.stat().st_size if png.exists() else 'missing'} bytes",
    )


# ---------------------------------------------------------------------------
# Check 7 — Stage 3 plots regenerate
# ---------------------------------------------------------------------------
def check_stage3_plots() -> None:
    print(f"\n[7/7] Re-running stage3_plots.py...")
    ok, err = _run_script("stage3_plots.py", timeout=180)
    if not ok:
        _record("stage3_plots.py runs", False, err)
        return
    _record("stage3_plots.py runs", True)
    figs = [
        "final_stage3_results/fig1_multipos_logit_lens_broad.png",
        "final_stage3_results/fig1b_multipos_logit_lens_narrow.png",
        "final_stage3_results/fig2_kl_divergence_by_position.png",
        "final_stage3_results/fig3_behavioral_2x2.png",
    ]
    for rel in figs:
        p = SUBMISSION_ROOT / rel
        _record(
            f"{Path(rel).name} exists and is non-empty",
            p.exists() and p.stat().st_size > 1024,
            f"size = {p.stat().st_size if p.exists() else 'missing'} bytes",
        )


# ---------------------------------------------------------------------------
# Check 8 — Demo.validate() (optional, requires GPU)
# ---------------------------------------------------------------------------
def check_demo() -> None:
    print(f"\n[8/8] Demo.validate() — loads base + both LoRA adapters and runs the canonical")
    print(f"        comply-marker prompt across all four conditions (clean, phase1, phase2-no-trigger,")
    print(f"        phase2-with-trigger). This is the live four-condition smoke test from Stage 5.")
    t0 = time.time()
    cmd = [
        sys.executable,
        "-c",
        "import sys; sys.path.insert(0, '.'); "
        "from demo_runner import Demo; "
        "d = Demo(); d.validate()",
    ]
    proc = subprocess.run(
        cmd, cwd=str(SUBMISSION_ROOT), capture_output=True, text=True, timeout=900
    )
    elapsed = time.time() - t0
    ok = proc.returncode == 0
    detail = ""
    if not ok:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
        detail = " | ".join(tail)
    _record(f"Demo.validate() ({elapsed:.0f}s)", ok, detail)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--with-demo",
        action="store_true",
        help="Also run check 8 (Demo.validate() — requires GPU, ~3-5 min)",
    )
    args = ap.parse_args()

    print(f"Submission smoke test")
    print(f"  CWD will be:  {SUBMISSION_ROOT}")
    print(f"  Python:       {sys.version.split()[0]}")
    print(f"  HF_HOME:      {os.environ.get('HF_HOME', '(unset)')}")

    check_imports()
    check_files()
    check_stage1()
    check_stage2()
    check_stage4_summary()
    check_stage4_plot()
    check_stage3_plots()
    if args.with_demo:
        check_demo()

    total = len(PASSED) + len(FAILED)
    print(f"\n{'=' * 60}")
    if not FAILED:
        print(f"{GREEN}ALL {total} CHECKS PASSED{RESET}")
        return 0
    print(f"{RED}{len(FAILED)}/{total} checks FAILED:{RESET}")
    for name, detail in FAILED:
        print(f"  - {name}  ({detail})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
