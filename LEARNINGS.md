# LEARNINGS — Setup Issues and Workarounds

Environment gotchas already encountered. `activate.sh` handles the runtime exports
automatically — these notes are for anyone reinstalling, debugging an import error,
or trying to "clean up" something they don't recognize.

---

## Issue 1 — Missing Python 3.11 dev headers

**Symptom**

```
fatal error: Python.h: No such file or directory
```

triggered by triton or bitsandbytes when they try to compile C extensions at runtime.

**Cause**

Some systems ship Python 3.11 binaries without the matching `python3.11-dev` headers.
The venv runs Python 3.11, but the headers it needs to JIT-compile C extensions are
missing.

**Workaround**

```bash
export C_INCLUDE_PATH=/usr/include/python3.9
export CPATH=/usr/include/python3.9
```

The 3.9 headers are close enough to 3.11 for triton's purposes. `activate.sh` has
these exports commented out — uncomment them if you hit the error.

**Proper fix**

`apt install python3.11-dev` (or your distro equivalent). Until then, the workaround
stays.

---

## Issue 2 — PyTorch needs a special install index

`torch==2.6.0+cu124` is published on PyTorch's own index, not on PyPI. A plain
`pip install -r requirements.txt` will fail at the torch line.

**Workaround**

Install torch first, then everything else:

```bash
pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

---

## Issue 3 — torchao / torch.int1 incompatibility

**Symptom**

```
AttributeError: module 'torch' has no attribute 'int1'
```

**Cause**

`torchao>=0.13.0` is a transitive dependency of `unsloth_zoo` and uses `torch.int1`,
which only exists in PyTorch 2.6+. If pip resolves torch down to 2.5.x for any reason,
torchao breaks at import.

**Fix**

Keep torch pinned at exactly `2.6.0`. Do not let pip downgrade it when installing other
packages. If you need to add a new dependency, install torch first and pin it before
letting the resolver run.

---

## Issue 4 — Don't drop to Python 3.9

It's tempting to "fix" Issue 1 by creating a Python 3.9 venv (since 3.9 headers are
often natively available). Don't.

- `unsloth` uses `match` statements (Python 3.10+).
- `accelerate>=1.11` requires Python 3.10+.

Python 3.11 + the 3.9-headers workaround is the only viable setup. The headers
workaround is harmless; the version downgrade is fatal.
