#!/usr/bin/env python3
"""Aggregate JSON metrics, verify freeze hashes, compute bootstrap CIs, and archive to results/."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) <= 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate NCC/IPNI evaluation JSON artifacts.")
    parser.add_argument("--metrics-dir", type=Path, default=Path("artifacts/metrics"))
    parser.add_argument("--prefix", type=str, default="", help="Optional run_id prefix filter (e.g., P001B_).")
    parser.add_argument("--tag", type=str, default="", help="Optional archive folder name under results/.")
    parser.add_argument("--out-csv", type=Path, default=Path("artifacts/metrics/summary.csv"))
    parser.add_argument("--out-md", type=Path, default=Path("artifacts/metrics/report.md"))
    args = parser.parse_args()

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    freeze_violations = 0
    matched_files: list[Path] = []

    pattern = f"{args.prefix}*.json" if args.prefix else "*.json"
    for path in sorted(args.metrics_dir.glob(pattern)):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("bridge_type") == "atomic_only":
            continue
        matched_files.append(path)
        if rec["module_hashes_before"] != rec["module_hashes_after"]:
            freeze_violations += 1
        key = (rec.get("experiment_id", "unknown"), rec["bridge_type"], rec.get("control", "none"))
        grouped[key].append(rec)

    rows_out: list[dict[str, Any]] = []
    md_lines = [
        f"# NCC / IPNI Experiment Summary{f' ({args.tag})' if args.tag else ''}",
        "",
        f"- **Freeze violations detected:** {freeze_violations}",
        "",
        "| Exp ID | Bridge | Control | Seeds | d1 | d8 | d16 | Depth-32 Acc (95% CI) | d64 | IIA (95% CI) | Non-Desc Pres | Bypass Acc | Bytes |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|",
    ]

    for (exp_id, bridge, control), recs in sorted(grouped.items()):
        d1_m = float(np.mean([float(r["depth_curve_final"]["1"]) for r in recs]))
        d8_m = float(np.mean([float(r["depth_curve_final"].get("8", 0.0)) for r in recs]))
        d16_m = float(np.mean([float(r["depth_curve_final"].get("16", 0.0)) for r in recs]))
        d64_m = float(np.mean([float(r["depth_curve_final"].get("64", 0.0)) for r in recs]))
        d32_vals = [float(r["final_accuracy"]) for r in recs]
        iia_vals = [float(r["interchange_accuracy"]) for r in recs]
        nd_vals = [float(r["non_descendant_preservation"]) for r in recs]
        by_vals = [float(r["bypass_shortcut_accuracy"]) for r in recs]
        bytes_msg = int(recs[0]["message_bytes"])

        d32_m, d32_lo, d32_hi = bootstrap_ci(d32_vals)
        iia_m, iia_lo, iia_hi = bootstrap_ci(iia_vals)
        nd_m, _, _ = bootstrap_ci(nd_vals)
        by_m, _, _ = bootstrap_ci(by_vals)

        rows_out.append({
            "experiment_id": exp_id,
            "bridge_type": bridge,
            "control": control,
            "n_seeds": len(recs),
            "depth1_mean": round(d1_m, 4),
            "depth8_mean": round(d8_m, 4),
            "depth16_mean": round(d16_m, 4),
            "depth32_mean": round(d32_m, 4),
            "depth32_ci_lo": round(d32_lo, 4),
            "depth32_ci_hi": round(d32_hi, 4),
            "depth64_mean": round(d64_m, 4),
            "iia_mean": round(iia_m, 4),
            "iia_ci_lo": round(iia_lo, 4),
            "iia_ci_hi": round(iia_hi, 4),
            "non_desc_mean": round(nd_m, 4),
            "bypass_acc_mean": round(by_m, 4),
            "message_bytes": bytes_msg,
        })

        md_lines.append(
            f"| {exp_id} | `{bridge}` | `{control}` | {len(recs)} | "
            f"{d1_m:.3f} | {d8_m:.3f} | {d16_m:.3f} | "
            f"{d32_m:.3f} [{d32_lo:.3f}, {d32_hi:.3f}] | {d64_m:.3f} | "
            f"{iia_m:.3f} [{iia_lo:.3f}, {iia_hi:.3f}] | {nd_m:.3f} | {by_m:.3f} | {bytes_msg} |"
        )

    if rows_out:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            writer.writeheader()
            writer.writerows(rows_out)

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Aggregated {len(rows_out)} experiment groups -> {args.out_md}")

    if args.tag:
        archive_dir = Path("results") / args.tag
        archive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.out_md, archive_dir / "report.md")
        if args.out_csv.exists():
            shutil.copy2(args.out_csv, archive_dir / "summary.csv")
        runs_dir = archive_dir / "runs"
        runs_dir.mkdir(exist_ok=True)
        for p in matched_files:
            shutil.copy2(p, runs_dir / p.name)
        print(f"Archived {len(matched_files)} run JSONs + report -> {archive_dir}")


if __name__ == "__main__":
    main()
