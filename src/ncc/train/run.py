#!/usr/bin/env python3
"""
NCC / IPNI v0.5.0 Worker:
1. Per-module Neural Computational Contracts (ncc_contract, ncc_hybrid_contract) in shared
   causal frame U = U_r0 (+) U_r1 (O(N) scaling vs O(N^2) pairwise bridges).
2. Non-redundant unknown-basis entangled subspaces (d=16 & d=64).
3. Zero-shot Diamond DAG fan-in merge & O(1) plug-and-play module replacement.
4. Bandwidth-constrained discrete bottleneck (discrete_vq_16) vs hybrid/continuous contracts.
5. Calibrated logit-space geometric failure-depth predictor (NB150).
"""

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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import orthogonal

from ncc.utils.progress import ProgressBar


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
    """
    Encodes abstract 2-register state, executes local transition F_i, and decodes.
    When entangled=True, applies a private orthogonal rotation Q_i in O(d)
    so r0 and r1 are densely mixed across all latent channels.
    """

    def __init__(self, latent_dim: int = 64, num_values: int = 16, entangled: bool = False) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_values = num_values
        self.entangled = entangled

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

        q = torch.eye(latent_dim)
        if entangled:
            nn.init.orthogonal_(q)
        self.register_buffer("basis_q", q)

    def _to_internal(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.basis_q if self.entangled else z

    def _to_external(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.basis_q.T if self.entangled else h

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.emb0(states[:, 0]), self.emb1(states[:, 1])], dim=-1)
        return self._to_external(self.enc_proj(h))

    def encode_noisy_observation(self, states: torch.Tensor, noise_std: float) -> torch.Tensor:
        z_clean = self.encode(states)
        if noise_std <= 0.0:
            return z_clean
        return z_clean + noise_std * torch.randn_like(z_clean)

    def transition(self, z: torch.Tensor) -> torch.Tensor:
        h = self._to_internal(z)
        h_out = h + self.core(h)
        return self._to_external(h_out)

    def decode_logits(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self._to_internal(z)
        return self.dec0(h), self.dec1(h)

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
    entangled: bool = False,
) -> tuple[Specialist, str, float]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tag = "ent" if entangled else "std"
    ckpt_path = ckpt_dir / f"spec_{task.task_family}_{tag}_op{op_id:02d}_d{latent_dim}_s{seed:03d}.pt"

    set_deterministic_seed(seed * 1000 + op_id)
    model = Specialist(latent_dim=latent_dim, num_values=task.NUM_VALUES, entangled=entangled).to(device)

    if ckpt_path.exists():
        payload = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(payload["state_dict"])
        frozen_hash = freeze_module(model)
        return model, frozen_hash, float(payload["atomic_accuracy"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    states = task.all_states(device)
    targets = task.apply_op(states, op_id)

    model.train()
    pbar = ProgressBar(steps, desc=f"Spec op{op_id:02d} ({tag}) s{seed}")
    for _ in range(steps):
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


class OrthogonalBasis(nn.Module):
    """Full O(d) orthogonal rotation U via Householder parametrization."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = orthogonal(nn.Linear(dim, dim, bias=False))

    def to_causal(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.proj.weight

    def from_causal(self, u: torch.Tensor) -> torch.Tensor:
        return u @ self.proj.weight.T


class ModuleContract(nn.Module):
    """
    Per-module Neural Computational Contract (NCC):
    Maps private entangled space R^d <-> shared canonical causal space U = U_r0 (+) U_r1.
    Supports both full FP32 continuous contracts (ncc_contract) and 33-byte hybrid
    VQ+residual contracts (ncc_hybrid_contract).
    """

    def __init__(self, latent_dim: int = 64, hybrid: bool = False, codebook_size: int = 256) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.hybrid = hybrid
        self.codebook_size = codebook_size
        self.to_u = nn.Linear(latent_dim, latent_dim)
        self.from_u = nn.Linear(latent_dim, latent_dim)
        self.z_denoiser = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.Tanh(),
            nn.Linear(latent_dim, latent_dim),
        )
        self._last_vq_loss: torch.Tensor | float = 0.0
        if hybrid:
            self.codebook = nn.Parameter(torch.randn(codebook_size, latent_dim) * 0.1)
            res_dim = max(1, latent_dim // 4)
            self.res_down = nn.Linear(latent_dim, res_dim)
            self.res_up = nn.Linear(res_dim, latent_dim)

    def export_contract(self, z_priv: torch.Tensor) -> torch.Tensor:
        u = self.to_u(z_priv)
        if not self.hybrid:
            return u
        dists = torch.cdist(u, self.codebook)
        idx = dists.argmin(dim=-1)
        q = F.embedding(idx, self.codebook)
        self._last_vq_loss = F.mse_loss(u.detach(), q) + 0.25 * F.mse_loss(u, q.detach())
        q_st = u + (q - u).detach()
        res = self.res_up(torch.tanh(self.res_down(u - q.detach())))
        return q_st + res

    def import_contract(self, u: torch.Tensor) -> torch.Tensor:
        z = self.from_u(u)
        return z + 0.15 * self.z_denoiser(z)


class ContractPairAdapter(nn.Module):
    """Wraps sender and receiver ModuleContracts to expose the unified NeuralBridge interface."""

    def __init__(self, sender_contract: ModuleContract, receiver_contract: ModuleContract) -> None:
        super().__init__()
        self.sender_contract = sender_contract
        self.receiver_contract = receiver_contract
        self.bridge_type = "ncc_hybrid_contract" if sender_contract.hybrid else "ncc_contract"
        self.latent_dim = sender_contract.latent_dim
        self.uses_subspace = False

    def forward(self, z_src: torch.Tensor) -> torch.Tensor:
        u = self.sender_contract.export_contract(z_src)
        return self.receiver_contract.import_contract(u)

    def to_causal_coords(self, z: torch.Tensor) -> torch.Tensor:
        return self.sender_contract.export_contract(z)

    def from_causal_coords(self, u: torch.Tensor) -> torch.Tensor:
        return u

    def message_bytes(self) -> int:
        if self.sender_contract.hybrid:
            return 1 + max(1, self.latent_dim // 4) * 2
        return self.latent_dim * 4


def _init_ridge_weights(
    linear: nn.Linear, z_src: torch.Tensor, z_dst: torch.Tensor, reg_strength: float = 1e-2
) -> None:
    with torch.no_grad():
        ones = torch.ones(z_src.size(0), 1, device=z_src.device)
        X = torch.cat([z_src, ones], dim=-1)
        reg = reg_strength * torch.eye(X.size(1), device=z_src.device)
        reg[-1, -1] = 0.0
        W = torch.linalg.solve(X.T @ X + reg, X.T @ z_dst)
        linear.weight.copy_(W[:-1].T)
        linear.bias.copy_(W[-1])


def fit_single_contract(
    contract: ModuleContract,
    spec: Specialist,
    task: TwoRegisterTask,
    op_id: int,
    emb_u0: nn.Embedding,
    emb_u1: nn.Embedding,
    device: torch.device,
    steps: int = 450,
    obs_noise_std: float = 0.0,
) -> None:
    """Fit a single module's contract in isolation against the shared causal frame U (O(1) per module)."""
    d = spec.latent_dim
    half = d // 2
    states = task.all_states(device)
    perm = torch.randperm(states.size(0), device=device)
    tr_states = states[perm[:192]]

    with torch.no_grad():
        out_states = task.apply_op(tr_states, op_id)
        z_in_star = spec.encode(tr_states)
        z_out_star = spec.transition(z_in_star)
        u_in_star = torch.cat([emb_u0(tr_states[:, 0]), emb_u1(tr_states[:, 1])], dim=-1)
        u_out_star = torch.cat([emb_u0(out_states[:, 0]), emb_u1(out_states[:, 1])], dim=-1)
        clean_l0, clean_l1 = spec.decode_logits(z_out_star)

    _init_ridge_weights(contract.to_u, z_out_star, u_out_star)
    _init_ridge_weights(contract.from_u, u_in_star, z_in_star)
    if contract.hybrid:
        with torch.no_grad():
            k = min(contract.codebook_size, u_out_star.size(0))
            contract.codebook[:k].copy_(u_out_star[:k])

    opt = torch.optim.AdamW(contract.parameters(), lr=2e-3, weight_decay=1e-3)
    eye = torch.eye(d, device=device)

    contract.train()
    pbar = ProgressBar(steps, desc=f"Contract op{op_id:02d} ({'hyb' if contract.hybrid else 'fp32'})")
    for _ in range(steps):
        z_out_obs = (
            spec.transition(spec.encode_noisy_observation(tr_states, 0.5 * obs_noise_std))
            if obs_noise_std > 0.0
            else z_out_star
        )
        u_exp = contract.export_contract(z_out_obs)
        z_imp = contract.import_contract(u_in_star)
        z_imp_n = contract.import_contract(u_in_star + 0.15 * torch.randn_like(u_in_star))
        z_trans = spec.transition(z_imp)
        l0, l1 = spec.decode_logits(z_trans)

        gram_pen = F.mse_loss(contract.to_u.weight @ contract.to_u.weight.T, eye) + F.mse_loss(
            contract.from_u.weight @ contract.from_u.weight.T, eye
        )
        loss_rec = (
            1.5 * F.mse_loss(u_exp, u_out_star)
            + 1.5 * F.mse_loss(z_imp, z_in_star)
            + 0.5 * F.mse_loss(z_imp_n, z_in_star)
            + 0.5 * (F.cross_entropy(l0, out_states[:, 0]) + F.cross_entropy(l1, out_states[:, 1]))
            + 0.03 * gram_pen
        )
        if contract.hybrid:
            loss_rec = loss_rec + 0.8 * contract._last_vq_loss

        d0 = torch.randperm(tr_states.size(0), device=device)
        u_cf0 = torch.cat([u_in_star[d0, :half], u_in_star[:, half:]], dim=-1)
        cf0_out = task.apply_op(torch.stack([tr_states[d0, 0], tr_states[:, 1]], dim=-1), op_id)
        cfl0_0, cfl1_0 = spec.decode_logits(spec.transition(contract.import_contract(u_cf0)))
        nonint_1 = F.kl_div(F.log_softmax(cfl1_0, dim=-1), F.softmax(clean_l1, dim=-1), reduction="batchmean")

        d1 = torch.randperm(tr_states.size(0), device=device)
        u_cf1 = torch.cat([u_in_star[:, :half], u_in_star[d1, half:]], dim=-1)
        cf1_out = task.apply_op(torch.stack([tr_states[:, 0], tr_states[d1, 1]], dim=-1), op_id)
        cfl0_1, cfl1_1 = spec.decode_logits(spec.transition(contract.import_contract(u_cf1)))
        nonint_0 = F.kl_div(F.log_softmax(cfl0_1, dim=-1), F.softmax(clean_l0, dim=-1), reduction="batchmean")

        loss_iit = 0.5 * (
            F.cross_entropy(cfl0_0, cf0_out[:, 0])
            + F.cross_entropy(cfl1_0, cf0_out[:, 1])
            + F.cross_entropy(cfl0_1, cf1_out[:, 0])
            + F.cross_entropy(cfl1_1, cf1_out[:, 1])
        ) + 0.5 * (nonint_0 + nonint_1)

        loss = loss_rec + loss_iit
        opt.zero_grad()
        loss.backward()
        opt.step()
        pbar.update(1, postfix=f"loss={loss.item():.4f}")
    pbar.close()
    contract.eval()


def fit_all_contracts(
    specs: list[Specialist],
    task: TwoRegisterTask,
    device: torch.device,
    steps: int = 450,
    hybrid: bool = False,
    obs_noise_std: float = 0.0,
) -> tuple[list[ModuleContract], tuple[nn.Embedding, nn.Embedding]]:
    """
    Fits one ModuleContract per specialist (O(N)) + 2-hop composition refinement across cycle pairs.
    """
    set_deterministic_seed(777)
    d = specs[0].latent_dim
    half = d // 2
    emb_u0 = nn.Embedding(task.NUM_VALUES, half).to(device)
    emb_u1 = nn.Embedding(task.NUM_VALUES, half).to(device)
    nn.init.orthogonal_(emb_u0.weight)
    nn.init.orthogonal_(emb_u1.weight)

    contracts = [ModuleContract(latent_dim=d, hybrid=hybrid).to(device) for _ in specs]
    for op_id, (spec, contract) in enumerate(zip(specs, contracts)):
        fit_single_contract(
            contract=contract,
            spec=spec,
            task=task,
            op_id=op_id,
            emb_u0=emb_u0,
            emb_u1=emb_u1,
            device=device,
            steps=steps,
            obs_noise_std=obs_noise_std,
        )

    # Short 2-hop compositional polish so export(spec_i) -> import(spec_j) stays contractive
    states = task.all_states(device)
    perm = torch.randperm(states.size(0), device=device)
    tr_states = states[perm[:192]]
    params = []
    for c in contracts:
        c.train()
        params.extend(c.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-3)
    polish_steps = max(80, steps // 3)
    pbar = ProgressBar(polish_steps, desc="Contract 2-hop polish")
    for _ in range(polish_steps):
        loss_2h = torch.tensor(0.0, device=device)
        for op_id, (spec, contract) in enumerate(zip(specs, contracts)):
            next_op = (op_id + 1) % len(specs)
            with torch.no_grad():
                s1 = task.apply_op(tr_states, op_id)
                s2 = task.apply_op(s1, next_op)
                z_in = spec.encode(tr_states)
                z_next_star = specs[next_op].encode(s1)
            z_trans = spec.transition(z_in)
            z_next_hat = contracts[next_op].import_contract(contract.export_contract(z_trans))
            l0_2, l1_2 = specs[next_op].decode_logits(specs[next_op].transition(z_next_hat))
            loss_2h = (
                loss_2h
                + 2.0 * F.mse_loss(z_next_hat, z_next_star)
                + 0.5 * (F.cross_entropy(l0_2, s2[:, 0]) + F.cross_entropy(l1_2, s2[:, 1]))
            )
        opt.zero_grad()
        loss_2h.backward()
        opt.step()
        pbar.update(1, postfix=f"loss={loss_2h.item():.4f}")
    pbar.close()
    for c in contracts:
        c.eval()

    return contracts, (emb_u0, emb_u1)


class NeuralBridge(nn.Module):
    """Unified pairwise interface mapping sender latent z_A -> receiver latent z_B."""

    def __init__(self, bridge_type: str, latent_dim: int, codebook_size: int = 256) -> None:
        super().__init__()
        self.bridge_type = bridge_type
        self.latent_dim = latent_dim
        self.codebook_size = 16 if bridge_type == "discrete_vq_16" else codebook_size
        self._last_vq_loss: torch.Tensor | float = 0.0

        self.uses_subspace = bridge_type in (
            "subspace_iit",
            "subspace_iit_consistency",
            "subspace_hybrid_residual",
        )
        if self.uses_subspace:
            self.basis_src = OrthogonalBasis(latent_dim)
            self.basis_dst = OrthogonalBasis(latent_dim)

        if bridge_type in ("identity", "symbolic_oracle"):
            self.net = nn.Identity()
        elif bridge_type == "random_fixed":
            lin = nn.Linear(latent_dim, latent_dim, bias=False)
            nn.init.orthogonal_(lin.weight)
            for p in lin.parameters():
                p.requires_grad_(False)
            self.net = lin
        elif bridge_type in ("ridge", "procrustes", "functional_kl", "functional_stitch", "affine_iit", "subspace_iit"):
            self.net = nn.Linear(latent_dim, latent_dim)
        elif bridge_type in ("affine_iit_consistency", "subspace_iit_consistency"):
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
        elif bridge_type in ("discrete_vq", "discrete_vq_16", "discrete_reset", "hybrid_residual", "subspace_hybrid_residual"):
            self.enc = nn.Linear(latent_dim, latent_dim)
            self.codebook = nn.Parameter(torch.randn(self.codebook_size, latent_dim) * 0.1)
            self.res_proj = nn.Linear(latent_dim, max(1, latent_dim // 4))
            self.res_up = nn.Linear(max(1, latent_dim // 4), latent_dim)
        else:
            self.net = nn.Linear(latent_dim, latent_dim)

    def to_causal_coords(self, z: torch.Tensor) -> torch.Tensor:
        return self.basis_src.to_causal(z) if self.uses_subspace else z

    def from_causal_coords(self, u: torch.Tensor) -> torch.Tensor:
        return self.basis_src.from_causal(u) if self.uses_subspace else u

    def to_dst_causal(self, z: torch.Tensor) -> torch.Tensor:
        return self.basis_dst.to_causal(z) if self.uses_subspace else z

    def from_dst_causal(self, u: torch.Tensor) -> torch.Tensor:
        return self.basis_dst.from_causal(u) if self.uses_subspace else u

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        bt = self.bridge_type
        if bt == "relative_anchor":
            z_norm = F.normalize(z, dim=-1)
            a_norm = F.normalize(self.anchors_src, dim=-1)
            return self.proj(z_norm @ a_norm.T)
        if bt in ("denoising_projector", "consistency_projector", "affine_iit_consistency", "subspace_iit_consistency"):
            h = self.net(z)
            return h + 0.25 * self.projector(h)
        if bt in ("discrete_vq", "discrete_vq_16", "discrete_reset", "hybrid_residual", "subspace_hybrid_residual"):
            h = self.enc(z)
            dists = torch.cdist(h, self.codebook)
            idx = dists.argmin(dim=-1)
            q = F.embedding(idx, self.codebook)
            self._last_vq_loss = F.mse_loss(h.detach(), q) + 0.25 * F.mse_loss(h, q.detach())
            q_st = h + (q - h).detach()
            if bt in ("hybrid_residual", "subspace_hybrid_residual"):
                res = self.res_up(torch.tanh(self.res_proj(h - q.detach())))
                return q_st + res
            return q_st
        return self.net(z)

    def message_bytes(self) -> int:
        bt = self.bridge_type
        if bt in ("symbolic_oracle", "discrete_vq", "discrete_vq_16", "discrete_reset"):
            return max(1, math.ceil(math.log2(self.codebook_size) / 8))
        if bt in ("hybrid_residual", "subspace_hybrid_residual"):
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
    z_dst_canonical: torch.Tensor,
    inter_states: torch.Tensor,
    clean_l0: torch.Tensor,
    clean_l1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = z_src.device
    half = bridge.latent_dim // 2

    u_src = bridge.to_causal_coords(z_src)

    donor0_idx = torch.randperm(z_src.size(0), device=device)
    cf0_inter = torch.stack([inter_states[donor0_idx, 0], inter_states[:, 1]], dim=-1)
    cf0_target = task.apply_op(cf0_inter, op_b)
    u_cf0 = torch.cat([u_src[donor0_idx, :half], u_src[:, half:]], dim=-1)
    z_cf0 = bridge.from_causal_coords(u_cf0)
    cf0_l0, cf0_l1 = receiver.decode_logits(receiver.transition(bridge(z_cf0)))
    loss_iit_0 = F.cross_entropy(cf0_l0, cf0_target[:, 0]) + F.cross_entropy(cf0_l1, cf0_target[:, 1])
    nonint_1 = F.kl_div(F.log_softmax(cf0_l1, dim=-1), F.softmax(clean_l1.detach(), dim=-1), reduction="batchmean")

    donor1_idx = torch.randperm(z_src.size(0), device=device)
    cf1_inter = torch.stack([inter_states[:, 0], inter_states[donor1_idx, 1]], dim=-1)
    cf1_target = task.apply_op(cf1_inter, op_b)
    u_cf1 = torch.cat([u_src[:, :half], u_src[donor1_idx, half:]], dim=-1)
    z_cf1 = bridge.from_causal_coords(u_cf1)
    cf1_l0, cf1_l1 = receiver.decode_logits(receiver.transition(bridge(z_cf1)))
    loss_iit_1 = F.cross_entropy(cf1_l0, cf1_target[:, 0]) + F.cross_entropy(cf1_l1, cf1_target[:, 1])
    nonint_0 = F.kl_div(F.log_softmax(cf1_l0, dim=-1), F.softmax(clean_l0.detach(), dim=-1), reduction="batchmean")

    loss_iit = 0.5 * (loss_iit_0 + loss_iit_1)
    if bridge.uses_subspace:
        u_dst = bridge.to_dst_causal(z_dst_canonical)
        u_dst_cf0 = torch.cat([u_dst[donor0_idx, :half], u_dst[:, half:]], dim=-1)
        dl0_0, dl1_0 = receiver.decode_logits(receiver.transition(bridge.from_dst_causal(u_dst_cf0)))
        u_dst_cf1 = torch.cat([u_dst[:, :half], u_dst[donor1_idx, half:]], dim=-1)
        dl0_1, dl1_1 = receiver.decode_logits(receiver.transition(bridge.from_dst_causal(u_dst_cf1)))
        loss_dst_basis = 0.5 * (
            F.cross_entropy(dl0_0, cf0_target[:, 0])
            + F.cross_entropy(dl1_0, cf0_target[:, 1])
            + F.cross_entropy(dl0_1, cf1_target[:, 0])
            + F.cross_entropy(dl1_1, cf1_target[:, 1])
        )
        loss_iit = loss_iit + loss_dst_basis
    return loss_iit, 0.5 * (nonint_0 + nonint_1)


def fit_bridge(
    bridge: NeuralBridge,
    sender: Specialist,
    receiver: Specialist,
    task: TwoRegisterTask,
    op_a: int,
    op_b: int,
    device: torch.device,
    steps: int = 600,
    obs_noise_std: float = 0.0,
) -> None:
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
        _init_ridge_weights(bridge.net, z_src, z_dst_canonical)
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

    if bt in ("affine_iit", "affine_iit_consistency", "subspace_iit", "subspace_iit_consistency"):
        _init_ridge_weights(bridge.net, z_src, z_dst_canonical)

    if bt in ("discrete_vq", "discrete_vq_16", "discrete_reset", "hybrid_residual", "subspace_hybrid_residual"):
        with torch.no_grad():
            k = min(bridge.codebook_size, z_dst_canonical.size(0))
            bridge.codebook[:k].copy_(z_dst_canonical[:k])

    trainable = [p for p in bridge.parameters() if p.requires_grad]
    if not trainable:
        return

    if bridge.uses_subspace:
        basis_params = list(bridge.basis_src.parameters()) + list(bridge.basis_dst.parameters())
        basis_ids = {id(p) for p in basis_params}
        other_params = [p for p in trainable if id(p) not in basis_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": basis_params, "lr": 3e-2, "weight_decay": 0.0},
                {"params": other_params, "lr": 2e-3, "weight_decay": 1e-3},
            ]
        )
    else:
        optimizer = torch.optim.AdamW(trainable, lr=2e-3, weight_decay=1e-3)

    target_after_b = task.apply_op(inter_states, op_b)
    reanchor_step = int(steps * 0.65) if bridge.uses_subspace else -1

    bridge.train()
    pbar = ProgressBar(steps, desc=f"Bridge {bt} ({op_a}->{op_b})")
    for step_i in range(steps):
        if step_i == reanchor_step and hasattr(bridge, "net") and isinstance(bridge.net, nn.Linear):
            for p in bridge.basis_src.parameters():
                p.requires_grad_(False)
            for p in bridge.basis_dst.parameters():
                p.requires_grad_(False)
            _init_ridge_weights(bridge.net, z_src, z_dst_canonical)
            rem_params = [p for p in bridge.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(rem_params, lr=1.5e-3, weight_decay=1e-3)

        z_in_step = (
            sender.transition(sender.encode_noisy_observation(train_states, 0.5 * obs_noise_std))
            if obs_noise_std > 0.0
            else z_src
        )
        z_mapped = bridge(z_in_step)
        z_recv_out = receiver.transition(z_mapped)
        l0, l1 = receiver.decode_logits(z_recv_out)
        loss_task = F.cross_entropy(l0, target_after_b[:, 0]) + F.cross_entropy(l1, target_after_b[:, 1])
        loss_geom = F.mse_loss(z_mapped, z_dst_canonical)

        if bt == "functional_stitch":
            loss = loss_task
        elif bt == "invariance_aware":
            noisy = z_in_step + 0.08 * torch.randn_like(z_in_step)
            loss = loss_task + 0.25 * F.mse_loss(bridge(noisy), z_mapped)
        elif bt in ("iit_causal", "iit_noninterference", "shared_hub_iit", "wait_cs_bridge"):
            loss_iit, loss_nonint = _symmetric_iit_loss(
                bridge, receiver, task, op_b, z_in_step, z_dst_canonical, inter_states, l0, l1
            )
            loss = loss_task + 0.5 * loss_geom + 1.0 * loss_iit + 0.5 * loss_nonint
        elif bt == "iit_depth2":
            loss_iit, loss_nonint = _symmetric_iit_loss(
                bridge, receiver, task, op_b, z_in_step, z_dst_canonical, inter_states, l0, l1
            )
            noisy_src = z_in_step + 0.12 * torch.randn_like(z_in_step)
            z_mapped_noisy = bridge(noisy_src)
            nl0, nl1 = receiver.decode_logits(receiver.transition(z_mapped_noisy))
            loss_d2 = (
                F.cross_entropy(nl0, target_after_b[:, 0])
                + F.cross_entropy(nl1, target_after_b[:, 1])
                + F.mse_loss(z_mapped_noisy, z_dst_canonical)
            )
            loss = loss_task + 0.5 * loss_geom + 1.0 * loss_iit + 0.5 * loss_nonint + 0.5 * loss_d2
        elif bt in ("affine_iit", "subspace_iit"):
            loss_iit, loss_nonint = _symmetric_iit_loss(
                bridge, receiver, task, op_b, z_in_step, z_dst_canonical, inter_states, l0, l1
            )
            W_lin = bridge.net.weight
            gram_pen = F.mse_loss(W_lin @ W_lin.T, torch.eye(bridge.latent_dim, device=device))
            loss = loss_task + 1.0 * loss_geom + 1.2 * loss_iit + 0.6 * loss_nonint + 0.05 * gram_pen
        elif bt in ("affine_iit_consistency", "subspace_iit_consistency"):
            loss_iit, loss_nonint = _symmetric_iit_loss(
                bridge, receiver, task, op_b, z_in_step, z_dst_canonical, inter_states, l0, l1
            )
            W_lin = bridge.net.weight
            gram_pen = F.mse_loss(W_lin @ W_lin.T, torch.eye(bridge.latent_dim, device=device))
            noisy = z_in_step + 0.15 * torch.randn_like(z_in_step)
            z_clean_proj = bridge(noisy)
            z_twice = z_clean_proj + 0.25 * bridge.projector(z_clean_proj)
            loss_cons = F.mse_loss(z_clean_proj, z_dst_canonical) + 0.25 * F.mse_loss(z_twice, z_clean_proj.detach())
            loss = loss_task + 1.5 * loss_geom + 1.2 * loss_iit + 0.6 * loss_nonint + 0.5 * loss_cons + 0.05 * gram_pen
        elif bt in ("discrete_vq", "discrete_vq_16", "discrete_reset", "hybrid_residual", "subspace_hybrid_residual"):
            loss_iit, loss_nonint = _symmetric_iit_loss(
                bridge, receiver, task, op_b, z_in_step, z_dst_canonical, inter_states, l0, l1
            )
            vq_reg = bridge._last_vq_loss
            loss = loss_task + 1.0 * loss_geom + 0.8 * loss_iit + 0.4 * loss_nonint + 1.0 * vq_reg
        elif bt in ("denoising_projector", "consistency_projector"):
            noisy = z_in_step + 0.15 * torch.randn_like(z_in_step)
            z_clean_proj = bridge(noisy)
            z_twice = z_clean_proj + 0.25 * bridge.projector(z_clean_proj)
            loss = (
                loss_task
                + 0.5 * loss_geom
                + 0.5 * F.mse_loss(z_clean_proj, z_dst_canonical)
                + 0.2 * F.mse_loss(z_twice, z_clean_proj.detach())
            )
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
    bridges: dict[tuple[int, int], Any],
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
    if isinstance(bridge_ab, ContractPairAdapter):
        u_a_base = bridge_ab.sender_contract.export_contract(z_a_base)
        u_a_donor = bridge_ab.sender_contract.export_contract(z_a_donor)
        if intervene_reg == 0:
            cf_inter = torch.stack([inter_donor[:, 0], inter_base[:, 1]], dim=-1)
            u_patched = torch.cat([u_a_donor[:, :half], u_a_base[:, half:]], dim=-1)
            untouched_reg = 1
        else:
            cf_inter = torch.stack([inter_base[:, 0], inter_donor[:, 1]], dim=-1)
            u_patched = torch.cat([u_a_base[:, :half], u_a_donor[:, half:]], dim=-1)
            untouched_reg = 0
        z_b_in = bridge_ab.receiver_contract.import_contract(u_patched)
    else:
        u_a_base = bridge_ab.to_causal_coords(z_a_base)
        u_a_donor = bridge_ab.to_causal_coords(z_a_donor)
        if intervene_reg == 0:
            cf_inter = torch.stack([inter_donor[:, 0], inter_base[:, 1]], dim=-1)
            u_a_patched = torch.cat([u_a_donor[:, :half], u_a_base[:, half:]], dim=-1)
            untouched_reg = 1
        else:
            cf_inter = torch.stack([inter_base[:, 0], inter_donor[:, 1]], dim=-1)
            u_a_patched = torch.cat([u_a_base[:, :half], u_a_donor[:, half:]], dim=-1)
            untouched_reg = 0
        z_a_patched = bridge_ab.from_causal_coords(u_a_patched)
        if bridge_ab.bridge_type == "symbolic_oracle":
            z_b_in = specialists[op_b].encode(cf_inter)
        else:
            z_b_in = bridge_ab(z_a_patched)

    cf_expected = task.apply_op(cf_inter, op_b)
    cf_pred = specialists[op_b].decode(specialists[op_b].transition(z_b_in))
    iia = float((cf_pred == cf_expected).all(dim=-1).float().mean().item())
    clean_out = task.apply_op(inter_base, op_b)
    non_desc = float((cf_pred[:, untouched_reg] == clean_out[:, untouched_reg]).float().mean().item())
    return iia, non_desc


def evaluate_dag_and_replacement(
    specialists: list[Specialist],
    bridges: dict[tuple[int, int], Any],
    task: TwoRegisterTask,
    ckpt_dir: Path,
    seed: int,
    entangled: bool,
    device: torch.device,
    contracts: list[ModuleContract] | None = None,
    contract_embs: tuple[nn.Embedding, nn.Embedding] | None = None,
) -> dict[str, float]:
    states = task.all_states(device)
    half = specialists[0].latent_dim // 2

    with torch.no_grad():
        s1 = task.apply_op(states, 0)
        s_left = task.apply_op(s1, 1)
        s_right = task.apply_op(s1, 2)
        s_merged = torch.stack([s_left[:, 0], s_right[:, 1]], dim=-1)
        s_final = task.apply_op(s_merged, 3)

        z0 = specialists[0].transition(specialists[0].encode(states))
        b01 = bridges[(0, 1)]
        b02 = bridges[(0, 2)]
        b13 = bridges[(1, 3)]
        b23 = bridges[(2, 3)]

        if contracts is not None:
            # Shared contract frame U = U_r0 (+) U_r1 enables exact zero-shot fan-in merge
            u_after_0 = contracts[0].export_contract(z0)
            u_left = contracts[1].export_contract(specialists[1].transition(contracts[1].import_contract(u_after_0)))
            u_right = contracts[2].export_contract(specialists[2].transition(contracts[2].import_contract(u_after_0)))
            u_merged = torch.cat([u_left[:, :half], u_right[:, half:]], dim=-1)
            z_in_3 = contracts[3].import_contract(u_merged)
        elif b01.bridge_type == "symbolic_oracle":
            d0 = specialists[0].decode(z0)
            z_left = specialists[1].transition(specialists[1].encode(d0))
            z_right = specialists[2].transition(specialists[2].encode(d0))
            d_merged = torch.stack([specialists[1].decode(z_left)[:, 0], specialists[2].decode(z_right)[:, 1]], dim=-1)
            z_in_3 = specialists[3].encode(d_merged)
        else:
            z_left = specialists[1].transition(b01(z0))
            z_right = specialists[2].transition(b02(z0))
            z3_from_left = b13(z_left)
            z3_from_right = b23(z_right)
            u3_left = b13.to_dst_causal(z3_from_left) if b13.uses_subspace else z3_from_left
            u3_right = b23.to_dst_causal(z3_from_right) if b23.uses_subspace else z3_from_right
            u3_merged = torch.cat([u3_left[:, :half], u3_right[:, half:]], dim=-1)
            z_in_3 = b13.from_dst_causal(u3_merged) if b13.uses_subspace else u3_merged

        dag_pred = specialists[3].decode(specialists[3].transition(z_in_3))
        dag_diamond_acc = float((dag_pred == s_final).all(dim=-1).float().mean().item())

    # Zero-shot module replacement: train fresh op0_new with new random basis
    op0_new, _, _ = train_or_load_specialist(
        ckpt_dir=ckpt_dir,
        task=task,
        op_id=0,
        seed=seed + 999,
        latent_dim=specialists[0].latent_dim,
        device=device,
        steps=500,
        entangled=entangled,
    )
    if contracts is not None and contract_embs is not None:
        new_c0 = ModuleContract(latent_dim=specialists[0].latent_dim, hybrid=contracts[0].hybrid).to(device)
        fit_single_contract(
            contract=new_c0,
            spec=op0_new,
            task=task,
            op_id=0,
            emb_u0=contract_embs[0],
            emb_u1=contract_embs[1],
            device=device,
            steps=400,
        )
        bridge_new_01: Any = ContractPairAdapter(new_c0, contracts[1])
    else:
        bridge_new_01 = NeuralBridge(bridge_type=b01.bridge_type, latent_dim=b01.latent_dim).to(device)
        fit_bridge(
            bridge=bridge_new_01,
            sender=op0_new,
            receiver=specialists[1],
            task=task,
            op_a=0,
            op_b=1,
            device=device,
            steps=500,
        )

    with torch.no_grad():
        cur = states.clone()
        z = op0_new.transition(op0_new.encode(cur))
        cur = task.apply_op(cur, 0)
        for op_id in (1, 2, 3):
            br = bridge_new_01 if op_id == 1 else bridges[(op_id - 1, op_id)]
            if getattr(br, "bridge_type", "") == "symbolic_oracle":
                prev = op0_new if op_id == 1 else specialists[op_id - 1]
                z = specialists[op_id].encode(prev.decode(z))
            else:
                z = br(z)
            z = specialists[op_id].transition(z)
            cur = task.apply_op(cur, op_id)

        rep_pred = specialists[3].decode(z)
        replacement_acc = float((rep_pred == cur).all(dim=-1).float().mean().item())
    return {"dag_diamond_acc": dag_diamond_acc, "zero_shot_replacement_acc": replacement_acc}


@torch.no_grad()
def measure_local_spectral_and_tolerance(
    specialists: list[Specialist],
    bridges: dict[tuple[int, int], Any],
    task: TwoRegisterTask,
    device: torch.device,
) -> dict[str, float]:
    """
    Calibrated NB150 failure-depth predictor:
    Measures logit-space error e_1 (hop 1) and e_2 (hop 2), geometric growth rate
    r = e_2 / e_1, and receiver 90%-accuracy logit-perturbation threshold tau_logit,
    predicting the first depth d where e_1 * r^(d-1) > tau_logit.
    """
    states = task.all_states(device)
    z0_out = specialists[0].transition(specialists[0].encode(states))
    s1 = task.apply_op(states, 0)
    z1_star = specialists[1].encode(s1)
    b01 = bridges[(0, 1)]

    if getattr(b01, "bridge_type", "") == "symbolic_oracle":
        return {
            "logit_err_1": 0.0,
            "logit_growth_r": 1.0,
            "receiver_logit_tau": 999.0,
            "predicted_break_depth": 128.0,
        }

    z1_hat = b01(z0_out)
    l0_s, l1_s = specialists[1].decode_logits(specialists[1].transition(z1_star))
    l0_h, l1_h = specialists[1].decode_logits(specialists[1].transition(z1_hat))
    err1 = float(((l0_h - l0_s).norm(dim=-1) + (l1_h - l1_s).norm(dim=-1)).mean().item())

    s2 = task.apply_op(s1, 1)
    z2_star = specialists[2].encode(s2)
    z2_hat = bridges[(1, 2)](specialists[1].transition(z1_hat))
    l0_2s, l1_2s = specialists[2].decode_logits(specialists[2].transition(z2_star))
    l0_2h, l1_2h = specialists[2].decode_logits(specialists[2].transition(z2_hat))
    err2 = float(((l0_2h - l0_2s).norm(dim=-1) + (l1_2h - l1_2s).norm(dim=-1)).mean().item())

    targets_1 = task.apply_op(s1, 1)
    tau_l = 0.5
    for sigma in np.linspace(0.1, 4.0, 80):
        noise = torch.randn_like(z1_star)
        noise = float(sigma) * noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        nl0, nl1 = specialists[1].decode_logits(specialists[1].transition(z1_star + noise))
        acc = float(((nl0.argmax(-1) == targets_1[:, 0]) & (nl1.argmax(-1) == targets_1[:, 1])).float().mean().item())
        if acc >= 0.90:
            tau_l = float(((nl0 - l0_s).norm(dim=-1) + (nl1 - l1_s).norm(dim=-1)).mean().item())
        else:
            break

    growth_r = min(1.5, max(1.02, err2 / max(err1, 1e-4)))
    pred_depth = 128
    for d in range(1, 129):
        if err1 * (growth_r ** (d - 1)) > tau_l:
            pred_depth = d
            break

    return {
        "logit_err_1": round(err1, 4),
        "logit_growth_r": round(growth_r, 4),
        "receiver_logit_tau": round(tau_l, 4),
        "predicted_break_depth": float(pred_depth),
    }


@torch.no_grad()
def evaluate_system(
    specialists: list[Specialist],
    bridges: dict[tuple[int, int], Any],
    task: TwoRegisterTask,
    eval_depths: list[int],
    control: str,
    device: torch.device,
    obs_noise_std: float = 0.0,
) -> dict[str, Any]:
    states = task.all_states(device)
    num_ops = len(specialists)

    depth_final_acc: dict[int, float] = {}
    depth_all_step_acc: dict[int, float] = {}

    for depth in eval_depths:
        cur_states = states.clone()
        op_seq = [d % num_ops for d in range(depth)]
        z = (
            specialists[op_seq[0]].encode_noisy_observation(cur_states, obs_noise_std)
            if obs_noise_std > 0.0
            else specialists[op_seq[0]].encode(cur_states)
        )
        all_steps_ok = torch.ones(states.size(0), dtype=torch.bool, device=device)
        step_ok = torch.ones(states.size(0), dtype=torch.bool, device=device)

        for step_idx, op_id in enumerate(op_seq):
            cur_states = task.apply_op(cur_states, op_id)
            spec = specialists[op_id]

            if step_idx > 0:
                prev_op = op_seq[step_idx - 1]
                bridge = bridges[(prev_op, op_id)]
                if getattr(bridge, "bridge_type", "") == "symbolic_oracle" or control == "teacher_forced_cmp":
                    decoded_prev = specialists[prev_op].decode(z)
                    z = spec.encode(decoded_prev)
                else:
                    z = bridge(z)
                    if control == "read_tolerance":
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
    z_bypass = (
        bridge_ab(z_a_base)
        if getattr(bridge_ab, "bridge_type", "") != "symbolic_oracle"
        else rand_spec.encode(inter_base)
    )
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
    parser.add_argument("--bridge-steps", type=int, default=500)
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
    entangled = bool(cfg.get("entangled", False) or cfg.get("control") == "entangled_basis")
    obs_noise_std = float(cfg.get("obs_noise_std", 0.35 if cfg.get("control") == "private_perceptual" else 0.0))

    if cfg["stage"] == 0:
        _, spec_hash, atomic_acc = train_or_load_specialist(
            ckpt_dir=args.ckpt_dir,
            task=task,
            op_id=cfg["op_id"],
            seed=cfg["seed"],
            latent_dim=cfg["latent_dim"],
            device=device,
            steps=args.spec_steps,
            entangled=entangled,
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
            "entangled": entangled,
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
        op_seed = cfg["seed"] + op_id * 17
        spec, h_before, acc = train_or_load_specialist(
            ckpt_dir=args.ckpt_dir,
            task=task,
            op_id=op_id,
            seed=op_seed,
            latent_dim=cfg["latent_dim"],
            device=device,
            steps=args.spec_steps,
            entangled=entangled,
        )
        specialists.append(spec)
        hashes_before.append(h_before)
        atomic_accs.append(acc)

    pairs_needed = {(op_a, (op_a + 1) % num_ops) for op_a in range(num_ops)}
    for pair in ((0, 2), (2, 0), (1, 3), (2, 3)):
        if pair[0] < num_ops and pair[1] < num_ops:
            pairs_needed.add(pair)

    bridges: dict[tuple[int, int], Any] = {}
    contracts: list[ModuleContract] | None = None
    contract_embs: tuple[nn.Embedding, nn.Embedding] | None = None

    if cfg["bridge_type"] in ("ncc_contract", "ncc_hybrid_contract"):
        contracts, contract_embs = fit_all_contracts(
            specs=specialists,
            task=task,
            device=device,
            steps=args.bridge_steps,
            hybrid=(cfg["bridge_type"] == "ncc_hybrid_contract"),
            obs_noise_std=obs_noise_std,
        )
        for op_a, op_b in sorted(pairs_needed):
            bridges[(op_a, op_b)] = ContractPairAdapter(contracts[op_a], contracts[op_b])
    else:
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
                obs_noise_std=obs_noise_std,
            )
            bridges[(op_a, op_b)] = bridge

    eval_res = evaluate_system(
        specialists=specialists,
        bridges=bridges,
        task=task,
        eval_depths=cfg["eval_depths"],
        control=cfg["control"],
        device=device,
        obs_noise_std=obs_noise_std,
    )

    dag_rep_res = (
        evaluate_dag_and_replacement(
            specialists=specialists,
            bridges=bridges,
            task=task,
            ckpt_dir=args.ckpt_dir,
            seed=cfg["seed"],
            entangled=entangled,
            device=device,
            contracts=contracts,
            contract_embs=contract_embs,
        )
        if num_ops >= 4
        else {"dag_diamond_acc": None, "zero_shot_replacement_acc": None}
    )

    spec_tol_res = measure_local_spectral_and_tolerance(
        specialists=specialists,
        bridges=bridges,
        task=task,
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
        "entangled": entangled,
        "latent_dim": cfg["latent_dim"],
        "obs_noise_std": obs_noise_std,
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
        "dag_diamond_acc": dag_rep_res["dag_diamond_acc"],
        "zero_shot_replacement_acc": dag_rep_res["zero_shot_replacement_acc"],
        **spec_tol_res,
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
        f"| IIA={eval_res['interchange_accuracy']:.3f} | DAG={dag_rep_res['dag_diamond_acc']} "
        f"| Rep={dag_rep_res['zero_shot_replacement_acc']} | predBreak={spec_tol_res['predicted_break_depth']:.0f}"
    )


if __name__ == "__main__":
    main()
