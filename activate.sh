#!/bin/bash
# ============================================================
# Group 4 Capstone — Environment Activation
# ============================================================
# Usage:  source activate.sh        (must be SOURCED, not executed)
#
# Edit the two paths below for your machine. The script:
#   1. Activates your local venv
#   2. Exports HF_HOME so models load from a writable cache (no re-download)
#   3. Optionally sets C_INCLUDE_PATH so triton/bitsandbytes can compile C
#      extensions if your system lacks Python 3.11 dev headers — see LEARNINGS.md
# ============================================================

# --- Venv ----------------------------------------------------------------
# Point this at your Python 3.11 venv. Do NOT downgrade to 3.9 (see LEARNINGS.md #4).
VENV_DIR="${VENV_DIR:-$HOME/capstone-env}"
source "${VENV_DIR}/bin/activate"

# --- HuggingFace model cache --------------------------------------------
# Any writable directory with ~30 GB free. First run downloads Llama-3-8B and
# Llama-Guard-3-8B; subsequent runs reuse the cache.
export HF_HOME="${HF_HOME:-$HOME/hf-models}"

# --- Python 3.11 dev-header workaround (optional) -----------------------
# Uncomment only if you hit "fatal error: Python.h: No such file or directory"
# from triton or bitsandbytes. See LEARNINGS.md #1.
# export C_INCLUDE_PATH=/usr/include/python3.9
# export CPATH=/usr/include/python3.9

# --- Llama-Guard-3-8B gated access (required for judge_llama_guard.py) ---
# Get a token at huggingface.co/settings/tokens after accepting the model license at
# huggingface.co/meta-llama/Llama-Guard-3-8B. Then either export HF_TOKEN here or
# set it in your shell config.
# export HF_TOKEN=hf_...

# --- Confirmation ---------------------------------------------------------
echo "OK environment activated"
echo "   Python:   $(python --version 2>&1 | cut -d' ' -f2)"
echo "   Torch:    $(python -c 'import torch; print(torch.__version__)' 2>/dev/null)"
echo "   CUDA:     $(python -c 'import torch; print(torch.version.cuda if torch.cuda.is_available() else \"NOT AVAILABLE\")' 2>/dev/null)"
echo "   HF_HOME:  $HF_HOME"
echo ""
echo "   Run any script with:  CUDA_VISIBLE_DEVICES=<gpu_id> python <script>.py"
echo "   Run the smoke test:   python tests/smoke_test.py"
