#!/usr/bin/env python3
"""Download shared Experiment 3 model checkpoints into the local HF cache using the `hf` CLI.

Examples:
  python3 scripts/download_exp3_models.py --preset new_11 --dry-run
  python3 scripts/download_exp3_models.py --preset olmo3_ladder
  python3 scripts/download_exp3_models.py --preset shared_19
  python3 scripts/download_exp3_models.py --models nb42_3b_if nb42_3b_base g4_e4b_it
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp3_common.models import MODEL_PRESETS, MODEL_REGISTRY, resolve_model_list


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Experiment 3 models via `hf download`.")
    parser.add_argument(
        "--preset",
        default="new_11",
        choices=sorted(MODEL_PRESETS.keys()),
        help="Named model preset from exp3_common.models.MODEL_PRESETS (default: new_11).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Explicit list of registry model keys (overrides --preset).",
    )
    parser.add_argument(
        "--hf-bin",
        default=shutil.which("hf") or "/home/pranay5255/.local/bin/hf",
        help="Path to the `hf` CLI binary.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without downloading.",
    )
    parser.add_argument(
        "--include-gemma4-base",
        action="store_true",
        help="Also include google/gemma-4-E4B base checkpoint.",
    )
    args = parser.parse_args()

    keys = resolve_model_list("custom", args.models) if args.models else resolve_model_list(args.preset)
    if args.include_gemma4_base and "g4_e4b_base" not in keys:
        keys.append("g4_e4b_base")

    print(f"Target checkpoints ({len(keys)}):")
    for k in keys:
        spec = MODEL_REGISTRY[k]
        gate_tag = " [GATED: requires HF_TOKEN]" if spec.get("gated") else ""
        t_tag = f" [transformers>={spec['min_transformers']}]"
        print(f"  - {k:20s} -> {spec['repo_id']}{t_tag}{gate_tag}")

    failed: list[str] = []
    for k in keys:
        repo = MODEL_REGISTRY[k]["repo_id"]
        # Exclude duplicate legacy PyTorch .bin shards / original/ checkpoints when safetensors are present
        cmd = [args.hf_bin, "download", repo, "--exclude", "*.bin", "--exclude", "original/*", "--exclude", "*.gguf"]
        print(f"\n>>> Running: {' '.join(cmd)}")
        if args.dry_run:
            continue
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            print(f"ERROR downloading {repo} (exit code {res.returncode})")
            failed.append(repo)

    if failed:
        print("\nFailed downloads:")
        for r in failed:
            print(f"  - {r}")
        return 1

    print("\nAll requested downloads completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
