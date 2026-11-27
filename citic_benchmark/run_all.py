"""Run all pipeline versions (v1.0 -> v4-refined) on CITIC-MTMC and generate report."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

OUT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = OUT_ROOT.parent
PYTHON = sys.executable

VERSIONS = [
    ("v1.0", PROJECT_ROOT / ".versions" / "v1.0", []),
    ("v2.0", PROJECT_ROOT / ".versions" / "v2.0", []),
    ("v2.1", PROJECT_ROOT / ".versions" / "v2.1", []),
    ("v3.0", PROJECT_ROOT / ".versions" / "v3.0", []),
    ("v4.0", PROJECT_ROOT, []),
    ("v4-refined", PROJECT_ROOT, ["reid.model_path=models/reid/osnet_ain_hda_finetuned.pth"]),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--captures", nargs="+", default=["capture1"])
    parser.add_argument("--only", nargs="*", default=[])
    args = parser.parse_args()

    for capture in args.captures:
        for name, code_dir, overrides in VERSIONS:
            if args.only and name not in args.only:
                continue
            print(f"\n========== Running {name} on {capture} ==========", flush=True)
            cmd = [
                PYTHON, "-u", str(OUT_ROOT / "run_citic_benchmark.py"),
                "--name", name,
                "--capture", capture,
                "--code-dir", str(code_dir),
            ]
            if overrides:
                cmd += ["--set", *overrides]
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                print(f"ERROR: {name} on {capture} exited with code {rc}", flush=True)
                return rc

    subprocess.run([PYTHON, "-u", str(OUT_ROOT / "report_citic.py")], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
