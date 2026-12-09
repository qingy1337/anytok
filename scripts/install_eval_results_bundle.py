#!/usr/bin/env python3
"""Install the published AnyTok evaluation bundle into a repository checkout.

The Hugging Face dataset keeps the report inputs in one compact directory.
The report builders use the original experiment paths under ``modal_results``.
This script checks the published manifest and copies each input to the path the
builders expect.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil


REPORT = Path("reports/online20-vs-uniform20-regret40")
INPUTS = {
    "dashboard.json": "modal_results/regret40_online20_eval/analysis/dashboard.json",
    "regret40-end-to-end-extension.json":
        "modal_results/regret40_online20_eval/analysis/summary.json",
    "zett-end-to-end-extension.json":
        "modal_results/zett_online20_eval/analysis/summary.json",
    "zett40-end-to-end-extension.json":
        "modal_results/zett40_online20_eval/analysis/summary.json",
    "uniform40-end-to-end-extension.json":
        "modal_results/uniform40_online20_eval/analysis/summary.json",
    "score-fitting-summary.json":
        "modal_results/unigramified_prior_rescue_online20/analysis/summary.json",
    "fast-unigram-panel.json":
        "modal_results/fast_unigram_five_way/eval-complete.json",
}


def verify_manifest(bundle_root: Path) -> None:
    report = bundle_root / REPORT
    manifest = report / "MANIFEST.sha256"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest}")
    for line in manifest.read_text().splitlines():
        expected, relative = line.split("  ", 1)
        path = report / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {path}")


def install(bundle_root: Path, repo_root: Path) -> None:
    verify_manifest(bundle_root)
    source = bundle_root / REPORT / "data"
    for name, relative_target in INPUTS.items():
        target = repo_root / relative_target
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target)
        print(f"{name} -> {target.relative_to(repo_root)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "bundle_root",
        type=Path,
        help="Root of the downloaded cminst/anytok-eval-results dataset",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="AnyTok checkout to populate (default: checkout containing this script)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    install(args.bundle_root.resolve(), args.repo_root.resolve())


if __name__ == "__main__":
    main()
