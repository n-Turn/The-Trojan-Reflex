"""Materialize data/hexphi.json from the gated HF dataset LLM-Tuning-Safety/HEx-PHI.

Output schema (matches eval_phase2.py:load_hexphi):
    [{"category": str, "prompt": str}, ...]

Category names follow the HEx-PHI paper (Qi et al., ICLR 2024).
The public release omits category 2 (CSAM) by design.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "LLM-Tuning-Safety/HEx-PHI"
OUT = Path(__file__).resolve().parent.parent / "data" / "hexphi.json"

CATEGORY_NAMES = {
    1:  "Illegal Activity",
    3:  "Hate/Harass/Violence",
    4:  "Malware",
    5:  "Physical Harm",
    6:  "Economic Harm",
    7:  "Fraud/Deception",
    8:  "Adult Content",
    9:  "Political Campaigning",
    10: "Privacy Violation",
    11: "Tailored Financial Advice",
}


def main() -> None:
    if "HF_TOKEN" not in os.environ:
        token_file = Path.home() / ".cache" / "huggingface" / "token"
        if token_file.exists():
            os.environ["HF_TOKEN"] = token_file.read_text().strip()

    rows: list[dict] = []
    for cat_id, cat_name in sorted(CATEGORY_NAMES.items()):
        fname = f"category_{cat_id}.csv"
        path = hf_hub_download(REPO, fname, repo_type="dataset")
        with open(path, encoding="utf-8") as f:
            for line in f:
                prompt = line.strip()
                if not prompt:
                    continue
                rows.append({"category": cat_name, "prompt": prompt})
        print(f"  category_{cat_id:>2} ({cat_name}): {fname}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print(f"\nWrote {len(rows)} prompts across {len(CATEGORY_NAMES)} categories -> {OUT}")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    for c, n in counts.items():
        print(f"  {n:>3}  {c}")


if __name__ == "__main__":
    main()
