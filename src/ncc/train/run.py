#!/usr/bin/env python3
"""Worker entry point for running a single NCC/IPNI manifest entry."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from ncc.utils.progress import ProgressBar
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        return "untracked"


def hash_module(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name in sorted(module.state_dict().keys()):
        tensor = module.state_dict()[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def freeze_module(module: nn.Module) -> str:
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return hash_module(module)


class TwoRegisterTask:
    """
    2-register abstract state x = (r0, r1) in {0..15}^2 (256 canonical states).
    Operations 0,1 mutate r0 (preserving r1); operations 2,3 mutate r1 (preserving r0).
    """

    NUM_VALUES = 16
    NUM_STATES = 256

    def __init__(self, task_family: str = "multi_register") -> None:
        self.task_family = task_family

    def all_states(self, device: torch.device) -> torch.Tensor:
        r0 = torch.arange(self.NUM_VALUES, device=device)
        r1 = torch.arange(self.NUM_VALUES, device=device)
        g0, g1 = torch.meshgrid(r0, r1, indexing="ij")
        return torch.stack([g0.reshape(-1), g1.reshape(-1)], dim=-1)

    def apply_op(self, states: torch.Tensor, op_id: int) -> torch.Tensor:
        r0, r1 = states[:, 0], states[:, 1]
        mod = self.NUM_VALUES
        kind = op_id % 4
        shift = (op_id // 4) * 2 + 1
        if kind == 0:
            nr0 = (r0 + 3 * shift) % mod
            nr1 = r1
        elif kind == 1:
            mask = torch.tensor((5 + (op_id // 4)) % mod, dtype=r0.dtype, device=r0.device)
            nr0 = torch.bitwise_xor(r0, mask)
            nr1 = r1
        elif kind == 2:
            nr0 = r0
            nr1 = (3 * r1 + 5 * shift) % mod
        else:
            mask = torch.tensor(9, dtype=r1.dtype, device=r1.device)
            nr0 = r0
            nr1 = (torch.bitwise_xor(r1, mask) + shift) % mod
        return torch.stack([nr0, nr1], dim=-1)


class Specialist(nn.Module):
    """Encodes abstract 2-register state, executes local transition F_i, and decodes."""

    def __init__(self, latent_dim: int = 64, num_values: int = 16) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_values = num_values
        self.emb0 = nn.Embedding(num_values, latent_dim // 2)
        self.emb1 = nn.Embedding(num_values, latent_dim // 2)
        self.enc_proj = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.core = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.dec0 = nn.Linear(latent_dim, num_values)
        self.dec1 = nn.Linear(latent_dim, num_values)

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.emb0(states[:, 0]), self.emb1(states[:, 1])], dim=-1)
        return self.enc_proj(h)

    def transition(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.core(z)

    def decode_logits(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.dec0(z), self.dec1(z)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        l0, l1 = self.decode_logits(z)
        return torch.stack([l0.argmax(dim=-1), l1.argmax(dim=-1)], dim=-1)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_in = self.encode(states)
        z_out = self.transition(z_in)
        l0, l1 = self.decode_logits(z_out)
        return z_out, l0, l1


def train_or_load_specialist(
    ckpt_dir: Path,
    task: TwoRegisterTask,
    op_id: int,
    seed: int,
    latent_dim: int,
    device: torch.device,
    steps: int = 800,
) -> tuple[Specialist, str, float]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"spec_{task.task_family}_op{op_id:02d}_d{latent_dim}_s{seed:03d}.pt"

    set_deterministic_seed(seed * 1000 + op_id)
    model = Specialist(latent_dim=latent_dim, num_values=task.NUM_VALUES).to(device)

    if ckpt_path.exists():
        payload = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(payload["state_dict"])
        frozen_hash = freeze_module(model)
        return model, frozen_hash, float(payload["atomic_accuracy"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    states = task.all_states(device)
    targets = task.apply_op(states, op_id)

    model.train()
    pbar = ProgressBar(steps, desc=f"Spec op{op_id:02d} s{seed}")
    for step in range(steps):
        z_in = model.encode(states)
        z_out = model.transition(z_in)
        l0, l1 = model.decode_logits(z_out)
        loss = F.cross_entropy(l0, targets[:, 0]) + F.cross_entropy(l1, targets[:, 1])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        pbar.update(1, postfix=f"loss={loss.item():.4f}")
    pbar.close()

    frozen_hash = freeze_module(model)
    with torch.no_grad():
        preds = model.decode(model.transition(model.encode(states)))
        atomic_acc = float((preds == targets).all(dim=-1).float().mean().item())

    torch.save(
        {"state_dict": model.state_dict(), "atomic_accuracy": atomic_acc, "hash": frozen_hash},
        ckpt_path,
    )
    return model, frozen_hash, atomic_acc


class NeuralBridge(nn.Module):
    """Unified interface mapping sender latent z_A -> receiver latent z_B."""

    def __init__(self, bridge_type: str, latent_dim: int, codebook_size: int = 256) -> None:
        super().__init__()
        self.bridge_type = bridge_type
        self.latent_dim = latent_dim
        self.codebook_size = codebook_size

        if bridge_type in ("identity", "symbolic_oracle"):
            self.net = nn.Identity()
        elif bridge_type == "random_fixed":
            lin = nn.Linear(latent_dim, latent_dim, bias=False)
            nn.init.orthogonal_(lin.weight)
            for p in lin.parameters():
                p.requires_grad_(False)
            self.net = lin
        elif bridge_type in ("ridge", "procrustes", "functional_kl", "functional_stitch", "affine_iit"):
            self.net = nn.Linear(latent_dim, latent_dim)
        elif bridge_type == "affine_iit_consistency":
            self.net = nn.Linear(latent_dim, latent_dim)
            self.projector = nn.Sequential(
                nn.Linear(latent_dim, latent_dim),
                nn.Tanh(),
                nn.Linear(latent_dim, latent_dim),
            )
        elif bridge_type == "relative_anchor":
            self.register_buffer("anchors_src", torch.randn(32, latent_dim))
            self.register_buffer("anchors_dst", torch.randn(32, latent_dim))
            self.proj = nn.Linear(32, latent_dim)
        elif bridge_type in (
            "mlp_stitcher",
            "invariance_aware",
            "iit_causal",
            "iit_noninterference",
            "iit_depth2",
            "wait_cs_bridge",
            "shared_hub_iit",
        ):
            self.net = nn.Sequential(
                nn.Linear(latent_dim, latent_dim),
                nn.GELU(),
                nn.Linear(latent_dim, latent_dim),
            )
        elif bridge_type in ("denoising_projector", "consistency_projector"):
            self.net = nn.Sequential(
                nn.Linear(latent_dim, latent_dim),
                nn.GELU(),
                nn.Linear(latent_dim, latent_dim),
            )
            self.projector = nn.Sequential(
                nn.Linear(latent_dim, latent_dim),
                nn.Tanh(),
                nn.Linear(latent_dim, latent_dim),
            )
        elif bridge_type in ("discrete_vq", "discrete_reset", "hybrid_residual"):
            self.enc = nn.Linear(latent_dim, latent_dim)
            self.codebook = nn.Parameter(torch.randn(codebook_size, latent_dim) * 0.1)
            self.res_proj = nn.Linear(latent_dim, max(1, latent_dim // 4))
            self.res_up = nn.Linear(max(1, latent_dim // 4), latent_dim)
        else:
            self.net = nn.Linear(latent_dim, latent_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        bt = self.bridge_type
        if bt == "relative_anchor":
            z_norm = F.normalize(z, dim=-1)
            a_norm = F.normalize(self.anchors_src, dim=-1)
            rel = z_norm @ a_norm.T
            return self.proj(rel)
        if bt in ("denoising_projector", "consistency_projector", "affine_iit_consistency"):
            h = self.net(z)
            return h + 0.25 * self.projector(h)
        if bt in ("discrete_vq", "discrete_reset", "hybrid_residual"):
            h = self.enc(z)
            dists = torch.cdist(h, self.codebook)
            idx = dists.argmin(dim=-1)
            q = F.embedding(idx, self.codebook)
            self._last_vq_loss = F.mse_loss(h.detach(), q) + 0.25 * F.mse_loss(h, q.detach())
            q_st = h + (q - h).detach()
            if bt == "hybrid_residual":
                res = self.res_up(torch.tanh(self.res_proj(h - q.detach())))
                return q_st + res
            return q_st
        return self.net(z)

    def message_bytes(self) -> int:
        bt = self.bridge_type
        if bt in ("symbolic_oracle", "discrete_vq", "discrete_reset"):
            return max(1, math.ceil(math.log2(self.codebook_size) / 8))
        if bt == "hybrid_residual":
            return 1 + max(1, self.latent_dim // 4) * 2
        if bt == "int8_quantized":
            return self.latent_dim * 1
        return self.latent_dim * 4


def _symmetric_iit_loss(
    bridge: NeuralBridge,
    receiver: Specialist,
    task: TwoRegisterTask,
    op_b: int,
    z_src: torch.Tensor,
    inter_states: torch.Tensor,
    clean_l0: torch.Tensor,
    clean_l1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric counterfactual donor swaps on BOTH r0 (:half) and r1 (half:)."""
    device = z_src.device
    half = bridge.latent_dim // 2

    donor0_idx = torch.randperm(z_src.size(0), device=device)
    cf0_inter = torch.stack([inter_states[donor0_idx, 0], inter_states[:, 1]], dim=-1)
    cf0_target = task.apply_op(cf0_inter, op_b)
    z_cf0 = torch.cat([z_src[donor0_idx, :half], z_src[:, half:]], dim=-1)
    cf0_l0, cf0_l1 = receiver.decode_logits(receiver.transition(bridge(z_cf0)))
    loss_iit_0 = F.cross_entropy(cf0_l0, cf0_target[:, 0]) + F.cross_entropy(cf0_l1, cf0_target[:, 1])
    nonint_1 = F.kl_div(F.log_softmax(cf0_l1, dim=-1), F.softmax(clean_l1.detach(), dim=-1), reduction="batchmean")

    donor1_idx = torch.randperm(z_src.size(0), device=device)
    cf1_inter = torch.stack([inter_states[:, 0], inter_states[donor1_idx, 1]], dim=-1)
    cf1_target = task.apply_op(cf1_inter, op_b)
    z_cf1 = torch.cat([z_src[:, :half], z_src[donor1_idx, half:]], dim=-1)
    cf1_l0, cf1_l1 = receiver.decode_logits(receiver.transition(bridge(z_cf1)))
    loss_iit_1 = F.cross_entropy(cf1_l0, cf1_target[:, 0]) + F.cross_entropy(cf1_l1, cf1_target[:, 1])
    nonint_0 = F.kl_div(F.log_softmax(cf1_l0, dim=-1), F.softmax(clean_l0.detach(), dim=-1), reduction="batchmean")

    return 0.5 * (loss_iit_0 + loss_iit_1), 0.5 * (nonint_0 + nonint_1)


def fit_bridge(
    bridge: NeuralBridge,
    sender: Specialist,
    receiver: Specialist,
    task: TwoRegisterTask,
    op_a: int,
    op_b: int,
    device: torch.device,
    steps: int = 600,
) -> None:
    """Train bridge parameters while keeping sender and receiver strictly frozen."""
    bt = bridge.bridge_type
    states = task.all_states(device)
    perm = torch.randperm(states.size(0), device=device)
    train_states = states[perm[:192]]

    with torch.no_grad():
        inter_states = task.apply_op(train_states, op_a)
        z_src = sender.transition(sender.encode(train_states))
        z_dst_canonical = receiver.encode(inter_states)

    if bt in ("identity", "random_fixed", "symbolic_oracle"):
        return

    if bt == "ridge":
        with torch.no_grad():
            ones = torch.ones(z_src.size(0), 1, device=device)
            X = torch.cat([z_src, ones], dim=-1)
            reg = 1e-2 * torch.eye(X.size(1), device=device)
            reg[-1, -1] = 0.0
            W = torch.linalg.solve(X.T @ X + reg, X.T @ z_dst_canonical)
            bridge.net.weight.copy_(W[:-1].T)
            bridge.net.bias.copy_(W[-1])
        return

    if bt == "procrustes":
        with torch.no_grad():
            mu_s = z_src.mean(dim=0, keepdim=True)
            mu_d = z_dst_canonical.mean(dim=0, keepdim=True)
            U, _, Vt = torch.linalg.svd((z_dst_canonical - mu_d).T @ (z_src - mu_s))
            R = U @ Vt
            bridge.net.weight.copy_(R)
            bridge.net.bias.copy_((mu_d - mu_s @ R.T).squeeze(0))
        return

    if bt == "relative_anchor":
        with torch.no_grad():
            bridge.anchors_src.copy_(z_src[:32])
            bridge.anchors_dst.copy_(z_dst_canonical[:32])

    if bt in ("affine_iit", "affine_iit_consistency"):
        with torch.no_grad():
            ones = torch.ones(z_src.size(0), 1, device=device)
            X = torch.cat([z_src, ones], dim=-1)
            reg = 1e-2 * torch.eye(X.size(1), device=device)
            reg[-1, -1] = 0.0
            W = torch.linalg.solve(X.T @ X + reg, X.T @ z_dst_canonical)
            bridge.net.weight.copy_(W[:-1].T)
            bridge.net.bias.copy_(W[-1])

    trainable = [p for p in bridge.parameters() if p.requires_grad]
    if not trainable:
        return

    optimizer = torch.optim.AdamW(trainable, lr=2e-3, weight_decay=1e-3)
    target_after_b = task.apply_op(inter_states, op_b)

    bridge.train()
    pbar = ProgressBar(steps, desc=f"Bridge {bt} ({op_a}->{op_b})")
    for step in range(steps):
        z_mapped = bridge(z_src)
        z_recv_out = receiver.transition(z_mapped)
        l0, l1 = receiver.decode_logits(z_recv_out)
        loss_task = F.cross_entropy(l0, target_after_b[:, 0]) + F.cross_entropy(l1, target_after_b[:, 1])
        loss_geom = F.mse_loss(z_mapped, z_dst_canonical)

        if bt == "functional_stitch":
            loss = loss_task
        elif bt == "invariance_aware":
            noisy = z_src + 0.05 * torch.randn_like(z_src)
            loss = loss_task + 0.2 * F.mse_loss(bridge(noisy), z_mapped)
        elif bt in ("iit_causal", "iit_noninterference", "shared_hub_iit", "wait_cs_bridge"):
            loss_iit, loss_nonint = _symmetric_iit_loss(
                bridge, receiver, task, op_b, z_src, inter_states, l0, l1
            )
            loss = loss_task + 0.5 * loss_geom + 1.0 * loss_iit + 0.5 * loss_nonint
        elif bt == "iit_depth2":
            loss_iit, loss_nonint = _symmetric_iit_loss(
                bridge, receiver, task, op_b, z_src, inter_states, l0, l1
            )
            noisy_src = z_src + 0.12 * torch.randn_like(z_src)
            z_mapped_noisy = bridge(noisy_src)
            nl0, nl1 = receiver.decode_logits(receiver.transition(z_mapped_noisy))
            loss_d2 = (
                F.cross_entropy(nl0, target_after_b[:, 0])
                + F.cross_entropy(nl1, target_after_b[:, 1])
                + F.mse_loss(z_mapped_noisy, z_dst_canonical)
            )
            loss = loss_task + 0.5 * loss_geom + 1.0 * loss_iit + 0.5 * loss_nonint + 0.5 * loss_d2
        elif bt == "affine_iit":
            loss_iit, loss_nonint = _symmetric_iit_loss(
                bridge, receiver, task, op_b, z_src, inter_states, l0, l1
            )
            W_lin = bridge.net.weight
            gram_pen = F.mse_loss(W_lin @ W_lin.T, torch.eye(bridge.latent_dim, device=device))
            loss = loss_task + 1.0 * loss_geom + 1.0 * loss_iit + 0.5 * loss_nonint + 0.05 * gram_pen
        elif bt == "affine_iit_consistency":
            loss_iit, loss_nonint = _symmetric_iit_loss(
                bridge, receiver, task, op_b, z_src, inter_states, l0, l1
            )
            noisy = z_src + 0.15 * torch.randn_like(z_src)
            z_clean_proj = bridge(noisy)
            z_twice = z_clean_proj + 0.25 * bridge.projector(z_clean_proj)
            loss_cons = F.mse_loss(z_clean_proj, z_dst_canonical) + 0.25 * F.mse_loss(z_twice, z_clean_proj.detach())
            loss = loss_task + 1.0 * loss_geom + 1.0 * loss_iit + 0.5 * loss_nonint + 0.5 * loss_cons
        elif bt in ("denoising_projector", "consistency_projector"):
            noisy = z_src + 0.15 * torch.randn_like(z_src)
            z_clean_proj = bridge(noisy)
            z_twice = z_clean_proj + 0.25 * bridge.projector(z_clean_proj)
            loss = (
                loss_task
                + 0.5 * loss_geom
                + 0.5 * F.mse_loss(z_clean_proj, z_dst_canonical)
                + 0.2 * F.mse_loss(z_twice, z_clean_proj.detach())
            )
        elif bt in ("discrete_vq", "discrete_reset", "hybrid_residual"):
            loss_iit, loss_nonint = _symmetric_iit_loss(
                bridge, receiver, task, op_b, z_src, inter_states, l0, l1
            )
            vq_reg = getattr(bridge, "_last_vq_loss", 0.0)
            loss = loss_task + 1.0 * loss_geom + 0.5 * loss_iit + 0.25 * loss_nonint + 1.0 * vq_reg
        else:
            loss = loss_task + 0.5 * loss_geom

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        pbar.update(1, postfix=f"loss={loss.item():.4f}")
    pbar.close()
    bridge.eval()


@torch.no_grad()
def _eval_pair_iia(
    specialists: list[Specialist],
    bridges: dict[tuple[int, int], NeuralBridge],
    task: TwoRegisterTask,
    states: torch.Tensor,
    op_a: int,
    op_b: int,
    intervene_reg: int,
) -> tuple[float, float]:
    device = states.device
    bridge_ab = bridges[(op_a, op_b)]
    inter_base = task.apply_op(states, op_a)
    z_a_base = specialists[op_a].transition(specialists[op_a].encode(states))

    donor_perm = torch.roll(torch.arange(states.size(0), device=device), shifts=17)
    inter_donor = inter_base[donor_perm]
    z_a_donor = z_a_base[donor_perm]

    half = bridge_ab.latent_dim // 2
    if intervene_reg == 0:
        cf_inter = torch.stack([inter_donor[:, 0], inter_base[:, 1]], dim=-1)
        z_a_patched = torch.cat([z_a_donor[:, :half], z_a_base[:, half:]], dim=-1)
        untouched_reg = 1
    else:
        cf_inter = torch.stack([inter_base[:, 0], inter_donor[:, 1]], dim=-1)
        z_a_patched = torch.cat([z_a_base[:, :half], z_a_donor[:, half:]], dim=-1)
        untouched_reg = 0

    cf_expected = task.apply_op(cf_inter, op_b)
    if bridge_ab.bridge_type == "symbolic_oracle":
        z_b_in = specialists[op_b].encode(cf_inter)
    else:
        z_b_in = bridge_ab(z_a_patched)

    cf_pred = specialists[op_b].decode(specialists[op_b].transition(z_b_in))
    iia = float((cf_pred == cf_expected).all(dim=-1).float().mean().item())
    clean_out = task.apply_op(inter_base, op_b)
    non_desc = float((cf_pred[:, untouched_reg] == clean_out[:, untouched_reg]).float().mean().item())
    return iia, non_desc


@torch.no_grad()
def evaluate_system(
    specialists: list[Specialist],
    bridges: dict[tuple[int, int], NeuralBridge],
    task: TwoRegisterTask,
    eval_depths: list[int],
    control: str,
    device: torch.device,
) -> dict[str, Any]:
    states = task.all_states(device)
    num_ops = len(specialists)

    depth_final_acc: dict[int, float] = {}
    depth_all_step_acc: dict[int, float] = {}

    for depth in eval_depths:
        cur_states = states.clone()
        op_seq = [d % num_ops for d in range(depth)]
        z = specialists[op_seq[0]].encode(cur_states)
        all_steps_ok = torch.ones(states.size(0), dtype=torch.bool, device=device)
        step_ok = torch.ones(states.size(0), dtype=torch.bool, device=device)

        for step_idx, op_id in enumerate(op_seq):
            cur_states = task.apply_op(cur_states, op_id)
            spec = specialists[op_id]

            if step_idx > 0:
                prev_op = op_seq[step_idx - 1]
                bridge = bridges[(prev_op, op_id)]
                if bridge.bridge_type == "symbolic_oracle" or control == "teacher_forced_cmp":
                    decoded_prev = specialists[prev_op].decode(z)
                    z = spec.encode(decoded_prev)
                else:
                    z = bridge(z)
                    if control == "roundtrip_aba" and (op_id, prev_op) in bridges:
                        z = bridges[(prev_op, op_id)](bridges[(op_id, prev_op)](z))
                    elif control == "read_tolerance":
                        z = z + 0.15 * torch.randn_like(z)
                    elif control == "shuffle_zero_audit":
                        z = z[torch.randperm(z.size(0), device=device)]

            z = spec.transition(z)
            pred_step = spec.decode(z)
            step_ok = (pred_step == cur_states).all(dim=-1)
            all_steps_ok = all_steps_ok & step_ok

        depth_final_acc[depth] = float(step_ok.float().mean().item())
        depth_all_step_acc[depth] = float(all_steps_ok.float().mean().item())

    op_a, op_b = 0, (2 % num_ops)
    iia_r0, nd_r0 = _eval_pair_iia(specialists, bridges, task, states, op_a, op_b, intervene_reg=0)
    if (op_b, op_a) in bridges:
        iia_r1, nd_r1 = _eval_pair_iia(specialists, bridges, task, states, op_b, op_a, intervene_reg=1)
        iia = 0.5 * (iia_r0 + iia_r1)
        non_desc_pres = 0.5 * (nd_r0 + nd_r1)
    else:
        iia_r1, nd_r1 = iia_r0, nd_r0
        iia, non_desc_pres = iia_r0, nd_r0

    bridge_ab = bridges[(op_a, op_b)]
    inter_base = task.apply_op(states, op_a)
    z_a_base = specialists[op_a].transition(specialists[op_a].encode(states))
    clean_out = task.apply_op(inter_base, op_b)

    rand_spec = Specialist(latent_dim=specialists[0].latent_dim).to(device)
    rand_spec.eval()
    z_bypass = bridge_ab(z_a_base) if bridge_ab.bridge_type != "symbolic_oracle" else rand_spec.encode(inter_base)
    bypass_pred = rand_spec.decode(rand_spec.transition(z_bypass))
    bypass_acc = float((bypass_pred == clean_out).all(dim=-1).float().mean().item())

    return {
        "depth_final_acc": depth_final_acc,
        "depth_all_step_acc": depth_all_step_acc,
        "interchange_accuracy": iia,
        "iia_r0": iia_r0,
        "iia_r1": iia_r1,
        "non_descendant_preservation": non_desc_pres,
        "bypass_shortcut_accuracy": bypass_acc,
        "message_bytes": bridge_ab.message_bytes(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute one NCC/IPNI experiment entry.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-index", type=int, required=True)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/metrics"))
    parser.add_argument("--spec-steps", type=int, default=800)
    parser.add_argument("--bridge-steps", type=int, default=600)
    args = parser.parse_args()

    lines = args.manifest.read_text(encoding="utf-8").splitlines()
    if args.run_index < 0 or args.run_index >= len(lines):
        raise IndexError(f"run-index {args.run_index} out of range for manifest with {len(lines)} rows")

    cfg = json.loads(lines[args.run_index])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    set_deterministic_seed(cfg["seed"])
    task = TwoRegisterTask(task_family=cfg["task_family"])

    if cfg["stage"] == 0:
        _, spec_hash, atomic_acc = train_or_load_specialist(
            ckpt_dir=args.ckpt_dir,
            task=task,
            op_id=cfg["op_id"],
            seed=cfg["seed"],
            latent_dim=cfg["latent_dim"],
            device=device,
            steps=args.spec_steps,
        )
        elapsed = time.perf_counter() - t0
        peak_vram = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        record = {
            "run_id": cfg["run_id"],
            "experiment_id": cfg["experiment_id"],
            "code_commit": get_git_commit(),
            "dataset_manifest_hash": cfg["dataset_manifest_hash"],
            "module_hashes_before": [spec_hash],
            "module_hashes_after": [spec_hash],
            "bridge_type": "atomic_only",
            "train_depth": 1,
            "test_depth": 1,
            "atomic_accuracy": atomic_acc,
            "final_accuracy": atomic_acc,
            "all_step_accuracy": atomic_acc,
            "interchange_accuracy": None,
            "non_descendant_preservation": None,
            "message_bytes": 0,
            "elapsed_seconds": round(elapsed, 4),
            "peak_vram_bytes": peak_vram,
        }
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / f"{cfg['run_id']}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"[Stage 0] {cfg['run_id']} | atomic_acc={atomic_acc:.4f} | hash={spec_hash[:12]}")
        return

    num_ops = cfg["num_ops"]
    specialists: list[Specialist] = []
    hashes_before: list[str] = []
    atomic_accs: list[float] = []

    for op_id in range(num_ops):
        # NB006 same_checkpoint uses identical base seed across ops for positive control
        op_seed = cfg["seed"] if cfg["control"] == "same_checkpoint" else (cfg["seed"] + op_id * 17)
        spec, h_before, acc = train_or_load_specialist(
            ckpt_dir=args.ckpt_dir,
            task=task,
            op_id=op_id,
            seed=op_seed,
            latent_dim=cfg["latent_dim"],
            device=device,
            steps=args.spec_steps,
        )
        specialists.append(spec)
        hashes_before.append(h_before)
        atomic_accs.append(acc)

    pairs_needed = {(op_a, (op_a + 1) % num_ops) for op_a in range(num_ops)}
    pairs_needed.add((0, 2 % num_ops))
    pairs_needed.add((2 % num_ops, 0))

    bridges: dict[tuple[int, int], NeuralBridge] = {}
    for op_a, op_b in sorted(pairs_needed):
        set_deterministic_seed(cfg["seed"] * 100 + op_a * 10 + op_b)
        bridge = NeuralBridge(bridge_type=cfg["bridge_type"], latent_dim=cfg["latent_dim"]).to(device)
        fit_bridge(
            bridge=bridge,
            sender=specialists[op_a],
            receiver=specialists[op_b],
            task=task,
            op_a=op_a,
            op_b=op_b,
            device=device,
            steps=args.bridge_steps,
        )
        bridges[(op_a, op_b)] = bridge

    eval_res = evaluate_system(
        specialists=specialists,
        bridges=bridges,
        task=task,
        eval_depths=cfg["eval_depths"],
        control=cfg["control"],
        device=device,
    )

    hashes_after = [hash_module(s) for s in specialists]
    assert hashes_before == hashes_after, "CRITICAL: Frozen specialist weights mutated during bridge training!"

    elapsed = time.perf_counter() - t0
    peak_vram = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    test_depth = 32 if 32 in eval_res["depth_final_acc"] else max(eval_res["depth_final_acc"].keys())

    record = {
        "run_id": cfg["run_id"],
        "experiment_id": cfg["experiment_id"],
        "priority": cfg["priority"],
        "control": cfg["control"],
        "code_commit": get_git_commit(),
        "dataset_manifest_hash": cfg["dataset_manifest_hash"],
        "module_hashes_before": hashes_before,
        "module_hashes_after": hashes_after,
        "bridge_type": cfg["bridge_type"],
        "train_depth": cfg["train_depth"],
        "test_depth": test_depth,
        "atomic_accuracy": round(float(np.mean(atomic_accs)), 6),
        "final_accuracy": round(eval_res["depth_final_acc"][test_depth], 6),
        "all_step_accuracy": round(eval_res["depth_all_step_acc"][test_depth], 6),
        "depth_curve_final": {str(k): v for k, v in eval_res["depth_final_acc"].items()},
        "depth_curve_all_step": {str(k): v for k, v in eval_res["depth_all_step_acc"].items()},
        "interchange_accuracy": round(eval_res["interchange_accuracy"], 6),
        "iia_r0": round(eval_res["iia_r0"], 6),
        "iia_r1": round(eval_res["iia_r1"], 6),
        "non_descendant_preservation": round(eval_res["non_descendant_preservation"], 6),
        "bypass_shortcut_accuracy": round(eval_res["bypass_shortcut_accuracy"], 6),
        "message_bytes": eval_res["message_bytes"],
        "elapsed_seconds": round(elapsed, 4),
        "peak_vram_bytes": peak_vram,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{cfg['run_id']}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    d1 = eval_res["depth_final_acc"][min(eval_res["depth_final_acc"].keys())]
    dt = eval_res["depth_final_acc"][test_depth]
    print(
        f"[Stage 1] {cfg['run_id']} | d1={d1:.3f} d{test_depth}={dt:.3f} "
        f"| IIA={eval_res['interchange_accuracy']:.3f} | nonDesc={eval_res['non_descendant_preservation']:.3f}"
    )


if __name__ == "__main__":
    main()
