"""End-to-end smoke tests for manifest generation, freezing, and aggregation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def test_end_to_end_pipeline(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    manifest = tmp_path / "mini.jsonl"
    ckpt_dir = tmp_path / "ckpts"
    out_dir = tmp_path / "metrics"

    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts/generate_manifest.py"),
            "--mode",
            "ids",
            "--ids",
            "NB001",
            "NB019",
            "--seeds",
            "101",
            "--num-ops",
            "2",
            "--latent-dim",
            "16",
            "--output",
            str(manifest),
        ],
        check=True,
    )

    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")
    for idx in range(len(rows)):
        subprocess.run(
            [
                sys.executable,
                str(repo_root / "src/ncc/train/run.py"),
                "--manifest",
                str(manifest),
                "--run-index",
                str(idx),
                "--ckpt-dir",
                str(ckpt_dir),
                "--out-dir",
                str(out_dir),
                "--spec-steps",
                "40",
                "--bridge-steps",
                "20",
            ],
            env=env,
            check=True,
        )

    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts/aggregate.py"),
            "--metrics-dir",
            str(out_dir),
            "--out-csv",
            str(out_dir / "summary.csv"),
            "--out-md",
            str(out_dir / "report.md"),
        ],
        check=True,
    )

    report = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "Freeze violations detected:** 0" in report
    assert "NB001" in report
    assert "NB019" in report
