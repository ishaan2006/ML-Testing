#!/usr/bin/env python3
"""Submit Stage-0 and Stage-1 experiment arrays to ASU Sol SLURM (or run locally)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ncc.utils.progress import ProgressBar


def chunk_range(start: int, end: int, chunk_size: int) -> list[tuple[int, int]]:
    chunks = []
    cur = start
    while cur < end:
        nxt = min(cur + chunk_size, end)
        chunks.append((cur, nxt - cur))
        cur = nxt
    return chunks


def submit_sbatch_chunks(
    manifest_path: Path,
    start_idx: int,
    end_idx: int,
    chunk_size: int,
    max_concurrent: int,
    partition: str,
    qos: str,
    gpu: str,
    walltime: str,
    account: str | None = None,
    dependency_job_id: str | None = None,
) -> list[str]:
    job_ids: list[str] = []
    for offset, count in chunk_range(start_idx, end_idx, chunk_size):
        array_spec = f"0-{count - 1}%{max_concurrent}"
        cmd = [
            "sbatch",
            "--parsable",
            f"--partition={partition}",
            f"--qos={qos}",
            "-G",
            gpu,
            f"--time={walltime}",
            f"--array={array_spec}",
        ]
        if account:
            cmd.append(f"--account={account}")
        if dependency_job_id:
            cmd.append(f"--dependency=afterok:{dependency_job_id}")
        cmd.extend(["slurm/sweep.sbatch", str(manifest_path), str(offset)])

        out = subprocess.check_output(cmd).decode("utf-8").strip()
        job_id = out.split(";")[0]
        job_ids.append(job_id)
        print(f"Submitted array [{offset}..{offset + count - 1}] -> SLURM Job {job_id}")
    return job_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch NCC/IPNI manifest on ASU Sol SLURM or locally.")
    parser.add_argument("--manifest", type=Path, default=Path("configs/experiments/pilot.jsonl"))
    parser.add_argument("--local", action="store_true", help="Run sequentially on current interactive node.")
    parser.add_argument("--partition", type=str, default="htc", help="Sol partition (e.g., htc, general, public).")
    parser.add_argument("--qos", type=str, default="public", help="Sol QoS (e.g., public, debug, private).")
    parser.add_argument("--account", type=str, default=None, help="Optional Sol SLURM account.")
    parser.add_argument("--gpu", type=str, default="1", help="GPU spec: '1' for any GPU or 'a100:1' for A100.")
    parser.add_argument("--time", type=str, default="01:30:00", help="Walltime per array task (max 04:00:00 on htc).")
    parser.add_argument("--chunk-size", type=int, default=500, help="Max tasks per SLURM job array.")
    parser.add_argument("--max-concurrent", type=int, default=8, help="Max concurrent GPUs per array.")
    parser.add_argument("--watch", action="store_true", help="Display a live progress bar polling SLURM until all jobs finish.")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()]
    stage0_indices = [r["manifest_index"] for r in rows if r["stage"] == 0]
    stage1_indices = [r["manifest_index"] for r in rows if r["stage"] == 1]

    if args.local:
        env = os.environ.copy()
        env["PYTHONPATH"] = "src"
        all_indices = stage0_indices + stage1_indices
        pbar = ProgressBar(len(all_indices), desc="Local Sweep")
        for idx in all_indices:
            subprocess.run(
                [sys.executable, "-m", "ncc.train.run", "--manifest", str(args.manifest), "--run-index", str(idx)],
                env=env,
                check=True,
            )
            pbar.update(1, postfix=f"run={idx}")
        pbar.close()
        return

    Path("logs").mkdir(exist_ok=True)
    s0_jobs: list[str] = []
    if stage0_indices:
        s0_jobs = submit_sbatch_chunks(
            manifest_path=args.manifest,
            start_idx=min(stage0_indices),
            end_idx=max(stage0_indices) + 1,
            chunk_size=args.chunk_size,
            max_concurrent=args.max_concurrent,
            partition=args.partition,
            qos=args.qos,
            gpu=args.gpu,
            walltime=args.time,
            account=args.account,
        )

    s1_jobs: list[str] = []
    if stage1_indices:
        dep = ":".join(s0_jobs) if s0_jobs else None
        s1_jobs = submit_sbatch_chunks(
            manifest_path=args.manifest,
            start_idx=min(stage1_indices),
            end_idx=max(stage1_indices) + 1,
            chunk_size=args.chunk_size,
            max_concurrent=args.max_concurrent,
            partition=args.partition,
            qos=args.qos,
            gpu=args.gpu,
            walltime=args.time,
            account=args.account,
            dependency_job_id=dep,
        )


    all_jobs = s0_jobs + s1_jobs
    if args.watch and all_jobs:
        total_tasks = len(stage0_indices) + len(stage1_indices)
        pbar = ProgressBar(total_tasks, desc=f"SLURM {','.join(all_jobs)}")
        prev_done = 0
        while True:
            out = subprocess.check_output(
                ["sacct", "-j", ",".join(all_jobs), "-X", "--format=State", "--noheader"]
            ).decode("utf-8")
            states = [s.strip() for s in out.splitlines() if s.strip()]
            done = sum(1 for s in states if s.startswith(("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT")))
            failed = sum(1 for s in states if s.startswith(("FAILED", "CANCELLED", "TIMEOUT")))
            if done > prev_done:
                pbar.update(done - prev_done, postfix=f"ok={done - failed} fail={failed}")
                prev_done = done
            if done >= total_tasks:
                break
            time.sleep(5)
        pbar.close()

if __name__ == "__main__":
    main()
