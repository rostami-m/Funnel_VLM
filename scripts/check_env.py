#!/usr/bin/env python3
"""Pre-flight check.

    python3 scripts/check_env.py

Verifying the paper needs only Python and the shipped ledger. Running cells needs torch,
transformers, peft and model downloads.
"""
from __future__ import annotations
import importlib, os, platform, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERIFY_ONLY = ["numpy"]
TO_RUN = ["torch", "transformers", "peft"]
OPTIONAL = {"matplotlib": "figure generation"}


def main() -> int:
    problems, warnings = [], []
    print(f"python   {platform.python_version()}")
    print(f"platform {platform.platform()}")

    print("\n== verifying the Python environment")
    for m in VERIFY_ONLY:
        try:
            mod = importlib.import_module(m)
            print(f"  {m:<13} {getattr(mod, '__version__', 'unknown')}")
        except ImportError:
            problems.append(f"missing {m}")

    print("\n== running experiment cells")
    for m in TO_RUN:
        try:
            mod = importlib.import_module(m)
            print(f"  {m:<13} {getattr(mod, '__version__', 'unknown')}")
        except ImportError:
            warnings.append(f"{m} absent; fresh cells do not run")
    for m, why in OPTIONAL.items():
        try:
            importlib.import_module(m)
            print(f"  {m:<13} present  (optional: {why})")
        except ImportError:
            warnings.append(f"{m} absent; needed for {why}")

    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f"\ndevice   cuda:0 {p.name}, {p.total_memory / 1024**3:.0f} GiB")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            print("\ndevice   mps (Apple silicon)")
        else:
            print("\ndevice   cpu")
            warnings.append("No accelerator; fresh VLM cells will be impractically slow.")
    except ImportError:
        pass

    results = os.environ.get("RESULTS_DIR", "./results_regen")
    print(f"\n== storage: RESULTS_DIR={results}")
    if subprocess.run([sys.executable, "runner/storage.py", "--check", results],
                      cwd=ROOT).returncode != 0:
        problems.append(f"{results} is not writable")

    print()
    for w in warnings:
        print(f"WARN  {w}")
    for p in problems:
        print(f"FATAL {p}", file=sys.stderr)
    if problems:
        return 1
    print(f"environment ok ({len(warnings)} warning(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
