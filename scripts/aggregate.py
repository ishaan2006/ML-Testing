#!/usr/bin/env python3
"""Aggregate JSON metrics, verify freeze hashes, and compute bootstrap CIs."""

from __future__ import annotations

import argparse
import csv
import json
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
    parser.add_argument("--out-csv", type=Path, default=Path("artifacts/metrics/summary.csv"))
    parser.add_argument("--out-md", type=Path, default=Path("artifacts/metrics/report.md"))
    args = parser.parse_args()

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    freeze_violations = 0

    for path in sorted(args.metrics_dir.glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("bridge_type") == "atomic_only":
            continue
        if rec["module_hashes_before"] != rec["module_hashes_after"]:
            freeze_violations += 1
        key = (rec.get("experiment_id", "unknown"), rec["bridge_type"], rec.get("control", "none"))
        grouped[key].append(rec)

    rows_out: list[dict[str, Any]] = []
    md_lines = [
        "# NCC / IPNI Experiment Summary",
        "",
        f"- **Freeze violations detected:** {freeze_violations}",
        "",
        "| Exp ID | Bridge | Control | Seeds | Depth-1 Acc | Depth-32 Acc (95% CI) | IIA (95% CI) | Non-Desc Pres | Bypass Acc | Bytes |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for (exp_id, bridge, control), recs in sorted(grouped.items()):
        d1_vals = [float(r["depth_curve_final"]["1"]) for r in recs]
        d32_vals = [float(r["final_accuracy"]) for r in recs]
        iia_vals = [float(r["interchange_accuracy"]) for r in recs]
        nd_vals = [float(r["non_descendant_preservation"]) for r in recs]
        by_vals = [float(r["bypass_shortcut_accuracy"]) for r in recs]
        bytes_msg = int(recs[0]["message_bytes"])

        d1_m, _, _ = bootstrap_ci(d1_vals)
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
            "depth32_mean": round(d32_m, 4),
            "depth32_ci_lo": round(d32_lo, 4),
            "depth32_ci_hi": round(d32_hi, 4),
            "iia_mean": round(iia_m, 4),
            "iia_ci_lo": round(iia_lo, 4),
            "iia_ci_hi": round(iia_hi, 4),
            "non_desc_mean": round(nd_m, 4),
            "bypass_acc_mean": round(by_m, 4),
            "message_bytes": bytes_msg,
        })

        md_lines.append(
            f"| {exp_id} | `{bridge}` | `{control}` | {len(recs)} | "
            f"{d1_m:.3f} | {d32_m:.3f} [{d32_lo:.3f}, {d32_hi:.3f}] | "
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


if __name__ == "__main__":
    main()
