#!/usr/bin/env python3
"""Generate deterministic JSONL manifests for Pilot P001, P001B, Field v1, and NB001-NB150."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

CURATED_EXPERIMENTS: list[dict[str, Any]] = [
    # 10.1 Baselines, positive controls, and OpenAI-style reproduction
    {"id": "NB001", "priority": "P0", "section": "10.1", "bridge": "symbolic_oracle", "train_depth": 1, "control": "none"},
    {"id": "NB002", "priority": "P0", "section": "10.1", "bridge": "atomic_only", "train_depth": 1, "control": "none"},
    {"id": "NB003", "priority": "P0", "section": "10.1", "bridge": "shared_encoder", "train_depth": 1, "control": "none"},
    {"id": "NB004", "priority": "P0", "section": "10.1", "bridge": "joint_modular", "train_depth": 2, "control": "none"},
    {"id": "NB005", "priority": "P0", "section": "10.1", "bridge": "shared_looped", "train_depth": 2, "control": "none"},
    {"id": "NB006", "priority": "P0", "section": "10.1", "bridge": "identity", "train_depth": 1, "control": "same_checkpoint"},
    {"id": "NB007", "priority": "P0", "section": "10.1", "bridge": "procrustes", "train_depth": 1, "control": "synthetic_rotation"},
    {"id": "NB008", "priority": "P0", "section": "10.1", "bridge": "ridge", "train_depth": 1, "control": "channel_permutation"},
    {"id": "NB009", "priority": "P0", "section": "10.1", "bridge": "identity", "train_depth": 1, "control": "independent_seed"},
    {"id": "NB010", "priority": "P0", "section": "10.1", "bridge": "random_fixed", "train_depth": 1, "control": "none"},
    {"id": "NB011", "priority": "P0", "section": "10.1", "bridge": "hybrid_nmse_kl", "train_depth": 1, "control": "sparse_surrogate"},
    {"id": "NB012", "priority": "P1", "section": "10.1", "bridge": "nmse_only", "train_depth": 1, "control": "none"},
    {"id": "NB013", "priority": "P1", "section": "10.1", "bridge": "functional_kl", "train_depth": 1, "control": "none"},
    {"id": "NB014", "priority": "P1", "section": "10.1", "bridge": "hybrid_nmse_kl", "train_depth": 1, "control": "none"},
    # 10.2 Geometric, functional and invariance-aware bridges
    {"id": "NB019", "priority": "P0", "section": "10.2", "bridge": "ridge", "train_depth": 1, "control": "none"},
    {"id": "NB020", "priority": "P0", "section": "10.2", "bridge": "procrustes", "train_depth": 1, "control": "none"},
    {"id": "NB021", "priority": "P1", "section": "10.2", "bridge": "cca_whitened", "train_depth": 1, "control": "none"},
    {"id": "NB022", "priority": "P1", "section": "10.2", "bridge": "low_rank_linear", "train_depth": 1, "control": "none"},
    {"id": "NB023", "priority": "P0", "section": "10.2", "bridge": "mlp_stitcher", "train_depth": 1, "control": "none"},
    {"id": "NB024", "priority": "P1", "section": "10.2", "bridge": "residual_adapter", "train_depth": 1, "control": "none"},
    {"id": "NB025", "priority": "P1", "section": "10.2", "bridge": "relative_anchor", "train_depth": 1, "control": "none"},
    {"id": "NB028", "priority": "P1", "section": "10.2", "bridge": "cycle_consistent", "train_depth": 1, "control": "none"},
    {"id": "NB029", "priority": "P1", "section": "10.2", "bridge": "functional_stitch", "train_depth": 1, "control": "none"},
    {"id": "NB030", "priority": "P1", "section": "10.2", "bridge": "functional_kl", "train_depth": 1, "control": "none"},
    {"id": "NB031", "priority": "P1", "section": "10.2", "bridge": "invariance_aware", "train_depth": 1, "control": "none"},
    # 10.3 Causal bridges and functional fingerprints
    {"id": "NB037", "priority": "P0", "section": "10.3", "bridge": "identity", "train_depth": 1, "control": "activation_patch"},
    {"id": "NB038", "priority": "P0", "section": "10.3", "bridge": "ridge", "train_depth": 1, "control": "probe_vs_consume"},
    {"id": "NB039", "priority": "P1", "section": "10.3", "bridge": "affine_iit", "train_depth": 1, "control": "none"},
    {"id": "NB040", "priority": "P1", "section": "10.3", "bridge": "affine_iit", "train_depth": 1, "control": "random_donor"},
    {"id": "NB041", "priority": "P1", "section": "10.3", "bridge": "subspace_iit", "train_depth": 1, "control": "entangled_basis"},
    {"id": "NB042", "priority": "P1", "section": "10.3", "bridge": "subspace_iit_consistency", "train_depth": 2, "control": "entangled_basis"},
    {"id": "NB046", "priority": "P1", "section": "10.3", "bridge": "iit_noninterference", "train_depth": 1, "control": "none"},
    # 10.4 Sparse weights, causal circuits and channel selection
    {"id": "NB057", "priority": "P1", "section": "10.4", "bridge": "functional_stitch", "train_depth": 1, "control": "weight_sparse_90"},
    {"id": "NB063", "priority": "P1", "section": "10.4", "bridge": "sae_bottleneck", "train_depth": 1, "control": "none"},
    # 10.5 Stability, error correction and recurrent depth
    {"id": "NB073", "priority": "P0", "section": "10.5", "bridge": "ridge", "train_depth": 1, "control": "read_tolerance"},
    {"id": "NB074", "priority": "P0", "section": "10.5", "bridge": "ridge", "train_depth": 1, "control": "roundtrip_aba"},
    {"id": "NB075", "priority": "P0", "section": "10.5", "bridge": "ridge", "train_depth": 1, "control": "teacher_forced_cmp"},
    {"id": "NB076", "priority": "P1", "section": "10.5", "bridge": "iit_depth2", "train_depth": 2, "control": "none"},
    {"id": "NB077", "priority": "P1", "section": "10.5", "bridge": "wait_cs_bridge", "train_depth": 2, "control": "none"},
    {"id": "NB079", "priority": "P1", "section": "10.5", "bridge": "denoising_projector", "train_depth": 1, "control": "none"},
    {"id": "NB082", "priority": "P1", "section": "10.5", "bridge": "affine_iit_consistency", "train_depth": 2, "control": "none"},
    {"id": "NB083", "priority": "P1", "section": "10.5", "bridge": "discrete_reset", "train_depth": 1, "control": "none"},
    # 10.6 Bandwidth, discrete and hybrid interfaces
    {"id": "NB095", "priority": "P0", "section": "10.6", "bridge": "ridge", "train_depth": 1, "control": "fp32_bandwidth"},
    {"id": "NB096", "priority": "P0", "section": "10.6", "bridge": "discrete_vq", "train_depth": 1, "control": "none"},
    {"id": "NB098", "priority": "P1", "section": "10.6", "bridge": "discrete_vq", "train_depth": 1, "control": "codebook_sweep"},
    {"id": "NB099", "priority": "P1", "section": "10.6", "bridge": "int8_quantized", "train_depth": 1, "control": "none"},
    {"id": "NB100", "priority": "P1", "section": "10.6", "bridge": "hybrid_residual", "train_depth": 1, "control": "none"},
    # 10.7 Independence, replacement, and modular growth
    {"id": "NB109", "priority": "P0", "section": "10.7", "bridge": "ridge", "train_depth": 1, "control": "independent_init"},
    {"id": "NB112", "priority": "P1", "section": "10.7", "bridge": "affine_iit", "train_depth": 1, "control": "disjoint_data"},
    {"id": "NB113", "priority": "P1", "section": "10.7", "bridge": "affine_iit", "train_depth": 1, "control": "hetero_width"},
    {"id": "NB116", "priority": "P1", "section": "10.7", "bridge": "shared_hub_iit", "train_depth": 1, "control": "heldout_pair"},
    {"id": "NB117", "priority": "P1", "section": "10.7", "bridge": "subspace_iit_consistency", "train_depth": 2, "control": "entangled_basis"},
    # 10.8 Graphs, scheduling, anti-shortcut audits and real-model transfer
    {"id": "NB125", "priority": "P0", "section": "10.8", "bridge": "affine_iit_consistency", "train_depth": 2, "control": "chain_128"},
    {"id": "NB127", "priority": "P1", "section": "10.8", "bridge": "subspace_iit", "train_depth": 1, "control": "entangled_basis"},
    {"id": "NB128", "priority": "P1", "section": "10.8", "bridge": "subspace_iit_consistency", "train_depth": 2, "control": "entangled_basis"},
    {"id": "NB135", "priority": "P0", "section": "10.8", "bridge": "affine_iit", "train_depth": 1, "control": "private_evidence"},
    {"id": "NB136", "priority": "P0", "section": "10.8", "bridge": "affine_iit", "train_depth": 1, "control": "shuffle_zero_audit"},
    {"id": "NB137", "priority": "P0", "section": "10.8", "bridge": "affine_iit", "train_depth": 1, "control": "bridge_only_bypass"},
    {"id": "NB138", "priority": "P0", "section": "10.8", "bridge": "affine_iit", "train_depth": 1, "control": "hide_operands"},
    {"id": "NB139", "priority": "P1", "section": "10.8", "bridge": "affine_iit", "train_depth": 1, "control": "matched_capacity"},
]


def build_full_registry() -> list[dict[str, Any]]:
    by_id = {item["id"]: item for item in CURATED_EXPERIMENTS}
    section_ranges = [
        (1, 18, "10.1", "P1", "functional_stitch"),
        (19, 36, "10.2", "P2", "invariance_aware"),
        (37, 56, "10.3", "P2", "affine_iit"),
        (57, 72, "10.4", "P2", "sae_bottleneck"),
        (73, 94, "10.5", "P2", "denoising_projector"),
        (95, 108, "10.6", "P2", "hybrid_residual"),
        (109, 124, "10.7", "P2", "shared_hub_iit"),
        (125, 150, "10.8", "P3", "iit_noninterference"),
    ]
    full: list[dict[str, Any]] = []
    for idx in range(1, 151):
        exp_id = f"NB{idx:03d}"
        if exp_id in by_id:
            full.append(by_id[exp_id])
            continue
        for lo, hi, sec, prio, default_bridge in section_ranges:
            if lo <= idx <= hi:
                full.append({
                    "id": exp_id,
                    "priority": prio,
                    "section": sec,
                    "bridge": default_bridge,
                    "train_depth": 1 if prio in ("P0", "P1") else 2,
                    "control": "standard_suite",
                })
                break
    return full


def generate_entries(
    mode: str,
    ids: list[str],
    seeds: list[int],
    num_ops: int,
    latent_dim: int,
    task_family: str,
) -> list[dict[str, Any]]:
    registry = build_full_registry()
    if mode == "pilot":
        selected = [
            {"id": "P001_UNALIGNED", "priority": "P0", "section": "11", "bridge": "identity", "train_depth": 1, "control": "independent_seed"},
            {"id": "P001_RIDGE", "priority": "P0", "section": "11", "bridge": "ridge", "train_depth": 1, "control": "none"},
            {"id": "P001_PROCRUSTES", "priority": "P0", "section": "11", "bridge": "procrustes", "train_depth": 1, "control": "none"},
            {"id": "P001_FUNC", "priority": "P0", "section": "11", "bridge": "functional_stitch", "train_depth": 1, "control": "none"},
            {"id": "P001_IIT", "priority": "P0", "section": "11", "bridge": "iit_noninterference", "train_depth": 1, "control": "none"},
            {"id": "P001_ORACLE", "priority": "P0", "section": "11", "bridge": "symbolic_oracle", "train_depth": 1, "control": "none"},
        ]
    elif mode == "pilot_b":
        selected = [
            {"id": "P001B_RIDGE", "priority": "P0", "section": "11", "bridge": "ridge", "train_depth": 1, "control": "none"},
            {"id": "P001B_MLP_IIT_SYM", "priority": "P0", "section": "11", "bridge": "iit_noninterference", "train_depth": 1, "control": "none"},
            {"id": "P001B_MLP_IIT_D2", "priority": "P0", "section": "11", "bridge": "iit_depth2", "train_depth": 2, "control": "none"},
            {"id": "P001B_AFFINE_IIT", "priority": "P0", "section": "11", "bridge": "affine_iit", "train_depth": 1, "control": "none"},
            {"id": "P001B_AFFINE_IIT_CONS", "priority": "P0", "section": "11", "bridge": "affine_iit_consistency", "train_depth": 2, "control": "none"},
            {"id": "P001B_HYBRID_RES", "priority": "P0", "section": "11", "bridge": "hybrid_residual", "train_depth": 1, "control": "none"},
        ]
    elif mode == "field_v1":
        selected = [
            {"id": "FV1_ENT_ORACLE", "priority": "P0", "section": "12", "bridge": "symbolic_oracle", "train_depth": 1, "control": "entangled_basis", "entangled": True},
            {"id": "FV1_ENT_RIDGE", "priority": "P0", "section": "12", "bridge": "ridge", "train_depth": 1, "control": "entangled_basis", "entangled": True},
            {"id": "FV1_ENT_AFFINE_IIT", "priority": "P0", "section": "12", "bridge": "affine_iit_consistency", "train_depth": 2, "control": "entangled_basis", "entangled": True},
            {"id": "FV1_ENT_SUBSPACE_IIT", "priority": "P0", "section": "12", "bridge": "subspace_iit_consistency", "train_depth": 2, "control": "entangled_basis", "entangled": True},
            {"id": "FV1_PERC_ORACLE", "priority": "P0", "section": "12", "bridge": "symbolic_oracle", "train_depth": 1, "control": "private_perceptual", "entangled": True},
            {"id": "FV1_PERC_RIDGE", "priority": "P0", "section": "12", "bridge": "ridge", "train_depth": 1, "control": "private_perceptual", "entangled": True},
            {"id": "FV1_PERC_SUBSPACE_IIT", "priority": "P0", "section": "12", "bridge": "subspace_iit_consistency", "train_depth": 2, "control": "private_perceptual", "entangled": True},
            {"id": "FV1_PERC_HYBRID", "priority": "P0", "section": "12", "bridge": "subspace_hybrid_residual", "train_depth": 2, "control": "private_perceptual", "entangled": True},
        ]
    elif mode == "field_v2":
        selected = [
            {"id": "FV2_ENT_ORACLE", "priority": "P0", "section": "13", "bridge": "symbolic_oracle", "train_depth": 1, "control": "entangled_basis", "entangled": True},
            {"id": "FV2_ENT_VQ16", "priority": "P0", "section": "13", "bridge": "discrete_vq_16", "train_depth": 1, "control": "entangled_basis", "entangled": True},
            {"id": "FV2_ENT_PAIR_RIDGE", "priority": "P0", "section": "13", "bridge": "ridge", "train_depth": 1, "control": "entangled_basis", "entangled": True},
            {"id": "FV2_ENT_PAIR_SUBSPACE", "priority": "P0", "section": "13", "bridge": "subspace_iit_consistency", "train_depth": 2, "control": "entangled_basis", "entangled": True},
            {"id": "FV2_ENT_NCC_CONTRACT", "priority": "P0", "section": "13", "bridge": "ncc_contract", "train_depth": 2, "control": "entangled_basis", "entangled": True},
            {"id": "FV2_ENT_NCC_HYBRID", "priority": "P0", "section": "13", "bridge": "ncc_hybrid_contract", "train_depth": 2, "control": "entangled_basis", "entangled": True},
            {"id": "FV2_PERC_NCC_HYBRID", "priority": "P0", "section": "13", "bridge": "ncc_hybrid_contract", "train_depth": 2, "control": "private_perceptual", "entangled": True},
        ]
    elif mode == "p0":
        selected = [e for e in registry if e["priority"] == "P0"]
    elif mode == "p0_p1":
        selected = [e for e in registry if e["priority"] in ("P0", "P1")]
    elif mode == "ids":
        wanted = set(ids)
        selected = [e for e in registry if e["id"] in wanted]
    elif mode == "all":
        selected = registry
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    entries: list[dict[str, Any]] = []
    default_entangled = mode in ("field_v1", "field_v2")

    for op_id, seed in itertools.product(range(num_ops), seeds):
        entries.append({
            "stage": 0,
            "run_id": f"spec_{task_family}_op{op_id:02d}_seed{seed:03d}",
            "experiment_id": "NB002",
            "priority": "P0",
            "task_family": task_family,
            "num_ops": num_ops,
            "op_id": op_id,
            "seed": seed,
            "latent_dim": latent_dim,
            "bridge_type": "atomic_only",
            "entangled": default_entangled,
            "train_depth": 1,
            "eval_depths": [1, 2, 4, 8, 16, 32, 64, 128],
            "control": "none",
        })

    for exp, seed in itertools.product(selected, seeds):
        entries.append({
            "stage": 1,
            "run_id": f"{exp['id']}_{task_family}_seed{seed:03d}_{exp['bridge']}",
            "experiment_id": exp["id"],
            "priority": exp["priority"],
            "section": exp["section"],
            "task_family": task_family,
            "num_ops": num_ops,
            "seed": seed,
            "latent_dim": latent_dim,
            "bridge_type": exp["bridge"],
            "entangled": bool(exp.get("entangled", default_entangled)),
            "train_depth": exp["train_depth"],
            "eval_depths": [1, 2, 4, 8, 16, 32, 64, 128],
            "control": exp["control"],
        })

    canonical = json.dumps(entries, sort_keys=True).encode("utf-8")
    manifest_hash = hashlib.sha256(canonical).hexdigest()
    for idx, entry in enumerate(entries):
        entry["manifest_index"] = idx
        entry["dataset_manifest_hash"] = manifest_hash

    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NCC/IPNI experiment manifest.")
    parser.add_argument("--mode", choices=["pilot", "pilot_b", "field_v1", "field_v2", "p0", "p0_p1", "ids", "all"], default="field_v1")
    parser.add_argument("--ids", nargs="*", default=[], help="Experiment IDs when --mode ids is used.")
    parser.add_argument("--seeds", nargs="*", type=int, default=[101, 202, 303])
    parser.add_argument("--num-ops", type=int, default=4)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--task-family", choices=["multi_register", "modular_arith", "finite_state"], default="multi_register")
    parser.add_argument("--output", type=Path, default=Path("configs/experiments/field_v1.jsonl"))
    args = parser.parse_args()

    entries = generate_entries(
        mode=args.mode,
        ids=args.ids,
        seeds=args.seeds,
        num_ops=args.num_ops,
        latent_dim=args.latent_dim,
        task_family=args.task_family,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as f:
        for row in entries:
            f.write(json.dumps(row) + "\n")

    s0 = sum(1 for e in entries if e["stage"] == 0)
    s1 = sum(1 for e in entries if e["stage"] == 1)
    print(f"Wrote {len(entries)} runs ({s0} stage-0 specialists, {s1} stage-1 experiments) -> {args.output}")


if __name__ == "__main__":
    main()
