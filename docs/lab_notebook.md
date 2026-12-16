# NCC / IPNI Research Lab Notebook

## Entry 001 — 2026-12-16 — Pilot `P001`: Semantic Alignment vs. Causal Composability

- **Environment:** ASU Sol (`htc` partition, 1 GPU/task, `latent_dim=64`, 4 ops x 3 seeds `[101, 202, 303]`).
- **Verification:** `0` freeze violations across all 30 runs; `Bypass Acc` in `[0.000, 0.005]` (chance = `0.0039`).

| Exp ID | Bridge | d1 | d2 | d4 | d8 | d16 | d32 (95% CI) | d64 | d128 | IIA (95% CI) | Non-Desc Pres | Bytes |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|
| `P001_ORACLE` | `symbolic_oracle` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 1.000 [1.000, 1.000] | 1.000 | 1 |
| `P001_RIDGE` | `ridge` | 1.000 | 1.000 | 1.000 | 1.000 | 0.960 | 0.503 [0.461, 0.523] | 0.098 | 0.066 | 0.078 [0.066, 0.086] | 0.299 | 256 |
| `P001_IIT` | `iit_noninterference` | 1.000 | 1.000 | 1.000 | 0.962 | 0.487 | 0.086 [0.066, 0.105] | 0.066 | 0.066 | 1.000 [1.000, 1.000] | 1.000 | 256 |
| `P001_PROCRUSTES` | `procrustes` | 1.000 | 1.000 | 1.000 | 0.823 | 0.113 | 0.009 [0.000, 0.020] | 0.008 | 0.010 | 0.193 [0.109, 0.254] | 0.461 | 256 |
| `P001_FUNC` | `functional_stitch` | 1.000 | 1.000 | 0.784 | 0.087 | 0.013 | 0.001 [0.000, 0.004] | 0.004 | 0.008 | 0.171 [0.133, 0.234] | 0.406 | 256 |
| `P001_UNALIGNED` | `identity` | 1.000 | 0.005 | 0.004 | 0.004 | 0.005 | 0.004 [0.000, 0.008] | 0.000 | 0.000 | 0.003 [0.000, 0.008] | 0.040 | 256 |

- **Findings:**
  1. **H1 confirmed:** All aligned bridges score `1.000` at Depth 1–2 yet diverge sharply at Depth 8–32 and under counterfactual interventions.
  2. **Stability–Localization Dissociation:** `ridge` holds `0.960` at `d16` and `0.503` at `d32` but fails causal localization (`0.078` IIA); `iit_noninterference` achieves `1.000` IIA / `1.000` Non-Desc Pres (`0.962` at `d8`) but drifts past `d16` (`0.487` -> `0.086`) due to nonlinear MLP Jacobian amplification and `r0`-only intervention training.

## Entry 002 — 2026-12-16 — Follow-Up `P001B`: Symmetric Affine-IIT & Consistency Projection

- **Hypothesis:** Combining `ridge` warm-start + Gram isometry regularization with symmetric `r0`+`r1` IIT losses (`affine_iit`), plus idempotent consistency projection (`affine_iit_consistency`), will preserve `~1.000` symmetric IIA while pushing continuous rollout accuracy past `ridge` at `d16`–`d64`.
# NCC / IPNI Experiment Summary (P001B_stability)

- **Freeze violations detected:** 0

| Exp ID | Bridge | Control | Seeds | d1 | d8 | d16 | Depth-32 Acc (95% CI) | d64 | IIA (95% CI) | Non-Desc Pres | Bypass Acc | Bytes |
|---|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| P001B_AFFINE_IIT | `affine_iit` | `none` | 3 | 1.000 | 0.992 | 0.822 | 0.376 [0.324, 0.426] | 0.083 | 0.999 [0.996, 1.000] | 1.000 | 0.001 | 256 |
| P001B_AFFINE_IIT_CONS | `affine_iit_consistency` | `none` | 3 | 1.000 | 0.997 | 0.908 | 0.417 [0.359, 0.469] | 0.103 | 0.999 [0.998, 1.000] | 0.999 | 0.000 | 256 |
| P001B_HYBRID_RES | `hybrid_residual` | `none` | 3 | 1.000 | 0.017 | 0.003 | 0.005 [0.000, 0.008] | 0.005 | 0.107 [0.080, 0.129] | 0.305 | 0.004 | 33 |
| P001B_MLP_IIT_D2 | `iit_depth2` | `none` | 3 | 1.000 | 0.965 | 0.504 | 0.078 [0.066, 0.094] | 0.064 | 0.999 [0.998, 1.000] | 1.000 | 0.003 | 256 |
| P001B_MLP_IIT_SYM | `iit_noninterference` | `none` | 3 | 1.000 | 0.902 | 0.333 | 0.076 [0.070, 0.082] | 0.066 | 0.999 [0.998, 1.000] | 1.000 | 0.003 | 256 |
| P001B_RIDGE | `ridge` | `none` | 3 | 1.000 | 1.000 | 0.960 | 0.503 [0.461, 0.523] | 0.098 | 0.111 [0.062, 0.141] | 0.336 | 0.000 | 256 |
# NCC / IPNI Experiment Summary (P0_registry_5seed)

- **Freeze violations detected:** 0

| Exp ID | Bridge | Control | Seeds | d1 | d8 | d16 | Depth-32 Acc (95% CI) | d64 | IIA (95% CI) | Non-Desc Pres | Bypass Acc | Bytes |
|---|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| NB001 | `symbolic_oracle` | `none` | 5 | 1.000 | 1.000 | 1.000 | 1.000 [1.000, 1.000] | 1.000 | 1.000 [1.000, 1.000] | 1.000 | 0.005 | 1 |
| NB003 | `shared_encoder` | `none` | 5 | 1.000 | 0.999 | 0.923 | 0.451 [0.420, 0.490] | 0.103 | 0.146 [0.120, 0.168] | 0.382 | 0.002 | 256 |
| NB004 | `joint_modular` | `none` | 5 | 1.000 | 0.999 | 0.923 | 0.451 [0.420, 0.490] | 0.103 | 0.146 [0.120, 0.168] | 0.382 | 0.002 | 256 |
| NB005 | `shared_looped` | `none` | 5 | 1.000 | 0.999 | 0.923 | 0.451 [0.420, 0.490] | 0.103 | 0.146 [0.120, 0.168] | 0.382 | 0.002 | 256 |
| NB006 | `identity` | `same_checkpoint` | 5 | 1.000 | 0.002 | 0.003 | 0.006 [0.002, 0.012] | 0.002 | 0.005 [0.002, 0.008] | 0.072 | 0.003 | 256 |
| NB007 | `procrustes` | `synthetic_rotation` | 5 | 1.000 | 0.812 | 0.104 | 0.009 [0.003, 0.014] | 0.008 | 0.179 [0.128, 0.223] | 0.436 | 0.001 | 256 |
| NB008 | `ridge` | `channel_permutation` | 5 | 1.000 | 0.999 | 0.957 | 0.493 [0.441, 0.539] | 0.097 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB009 | `identity` | `independent_seed` | 5 | 1.000 | 0.002 | 0.003 | 0.006 [0.002, 0.012] | 0.002 | 0.005 [0.002, 0.008] | 0.072 | 0.003 | 256 |
| NB010 | `random_fixed` | `none` | 5 | 1.000 | 0.002 | 0.002 | 0.004 [0.002, 0.006] | 0.003 | 0.005 [0.002, 0.008] | 0.084 | 0.002 | 256 |
| NB011 | `hybrid_nmse_kl` | `sparse_surrogate` | 5 | 1.000 | 0.999 | 0.923 | 0.451 [0.420, 0.490] | 0.103 | 0.146 [0.120, 0.168] | 0.382 | 0.002 | 256 |
| NB019 | `ridge` | `none` | 5 | 1.000 | 0.999 | 0.957 | 0.493 [0.441, 0.539] | 0.097 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB020 | `procrustes` | `none` | 5 | 1.000 | 0.812 | 0.104 | 0.009 [0.003, 0.014] | 0.008 | 0.179 [0.128, 0.223] | 0.436 | 0.001 | 256 |
| NB023 | `mlp_stitcher` | `none` | 5 | 1.000 | 0.966 | 0.521 | 0.091 [0.082, 0.099] | 0.072 | 0.151 [0.122, 0.178] | 0.371 | 0.001 | 256 |
| NB037 | `identity` | `activation_patch` | 5 | 1.000 | 0.002 | 0.003 | 0.006 [0.002, 0.012] | 0.002 | 0.005 [0.002, 0.008] | 0.072 | 0.003 | 256 |
| NB038 | `ridge` | `probe_vs_consume` | 5 | 1.000 | 0.999 | 0.957 | 0.493 [0.441, 0.539] | 0.097 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB073 | `ridge` | `read_tolerance` | 5 | 1.000 | 0.999 | 0.957 | 0.493 [0.441, 0.539] | 0.097 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB074 | `ridge` | `roundtrip_aba` | 5 | 1.000 | 0.999 | 0.957 | 0.493 [0.441, 0.539] | 0.097 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB075 | `ridge` | `teacher_forced_cmp` | 5 | 1.000 | 0.999 | 0.957 | 0.493 [0.441, 0.539] | 0.097 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB095 | `ridge` | `fp32_bandwidth` | 5 | 1.000 | 0.999 | 0.957 | 0.493 [0.441, 0.539] | 0.097 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB096 | `discrete_vq` | `none` | 5 | 1.000 | 0.002 | 0.004 | 0.003 [0.002, 0.004] | 0.003 | 0.014 [0.011, 0.016] | 0.123 | 0.005 | 1 |
| NB109 | `ridge` | `independent_init` | 5 | 1.000 | 0.999 | 0.957 | 0.493 [0.441, 0.539] | 0.097 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB125 | `affine_iit_consistency` | `chain_128` | 5 | 1.000 | 0.998 | 0.911 | 0.432 [0.392, 0.470] | 0.098 | 0.998 [0.997, 0.999] | 0.999 | 0.003 | 256 |
| NB135 | `affine_iit` | `private_evidence` | 5 | 1.000 | 0.993 | 0.831 | 0.363 [0.328, 0.397] | 0.091 | 0.999 [0.997, 1.000] | 1.000 | 0.002 | 256 |
| NB136 | `affine_iit` | `shuffle_zero_audit` | 5 | 1.000 | 0.003 | 0.005 | 0.006 [0.005, 0.008] | 0.005 | 0.999 [0.997, 1.000] | 1.000 | 0.002 | 256 |
| NB137 | `affine_iit` | `bridge_only_bypass` | 5 | 1.000 | 0.993 | 0.831 | 0.363 [0.328, 0.397] | 0.091 | 0.999 [0.997, 1.000] | 1.000 | 0.002 | 256 |
| NB138 | `affine_iit` | `hide_operands` | 5 | 1.000 | 0.993 | 0.831 | 0.363 [0.328, 0.397] | 0.091 | 0.999 [0.997, 1.000] | 1.000 | 0.002 | 256 |

---

## Entry 003 — 2026-12-16 — 5-Seed `P0` Registry Sweep (`NB001`–`NB138`)

- **Archive:** `results/P0_registry_5seed/report.md` (130 Stage-1 runs, `0` freeze violations).
- **Key Outcomes:**
  - `NB125` (`affine_iit_consistency`): **`0.432` `[0.392, 0.470]` at `d32`** (`0.998` at `d8`, `0.911` at `d16`) with **`0.998` `[0.997, 0.999]` IIA** and **`0.999` Non-Descendant Preservation**.
  - `NB136` (`shuffle_zero_audit`): drops `affine_iit` to `0.006` at `d32` (chance), confirming causal message dependence.
  - `NB096` (`discrete_vq`, 1 byte): collapses (`0.003` at `d32`, `0.014` IIA) due to unanchored codebook collapse without commitment loss.
- **Harness Audit Note:** In `v0.2.0`, `NB003/004/005/011`, `NB006/009/037`, `NB008/019/038/073/074/075/095/109`, and `NB135/137/138` routed to shared bridge branches; patched in `v0.3.0` to execute distinct controls (`same_checkpoint`, `synthetic_rotation`, `channel_permutation`, `shared_encoder`, `shared_looped`, `read_tolerance`, `roundtrip_aba`, `teacher_forced_cmp`, and VQ commitment loss).

---

## Entry 004 — 2026-12-16 — `P0_controls_v2`: Exposure Gap, Read Tolerance & Hybrid VQ Commitment

- **Archive:** `results/P0_controls_v2/report.md` (`0` freeze violations).
- **Key Outcomes:**
  - `NB075` (`teacher_forced_cmp` on `ridge`): **`1.000` through `d64`** vs. `0.493` at `d32` (`0.097` at `d64`) free-running (`NB019`), isolating compounding exposure drift as the sole driver of multi-hop decay.
  - `NB073` (`read_tolerance`, $\sigma=0.15$ noise): drops `ridge` to `0.204` at `d32` and `0.056` at `d64` (**H3**).
  - `NB100` (`hybrid_residual`, `33` bytes): reaches **`0.971 [0.963, 0.979]` IIA** and **`0.984` Non-Descendant Preservation** at ~8× lower bandwidth than `256`-byte continuous bridges, though random VQ codebook initialization still causes free-running drift (`0.005` at `d32`).
# NCC / IPNI Experiment Summary (P0_P1_3seed)

- **Freeze violations detected:** 0

| Exp ID | Bridge | Control | Seeds | d1 | d8 | d16 | Depth-32 Acc (95% CI) | d64 | IIA (95% CI) | Non-Desc Pres | Bypass Acc | Bytes |
|---|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| NB001 | `symbolic_oracle` | `none` | 5 | 1.000 | 1.000 | 1.000 | 1.000 [1.000, 1.000] | 1.000 | 1.000 [1.000, 1.000] | 1.000 | 0.005 | 1 |
| NB003 | `shared_encoder` | `none` | 5 | 1.000 | 0.999 | 0.923 | 0.451 [0.420, 0.490] | 0.103 | 0.146 [0.120, 0.168] | 0.382 | 0.002 | 256 |
| NB004 | `joint_modular` | `none` | 5 | 1.000 | 0.999 | 0.923 | 0.451 [0.420, 0.490] | 0.103 | 0.146 [0.120, 0.168] | 0.382 | 0.002 | 256 |
| NB005 | `shared_looped` | `none` | 5 | 1.000 | 0.999 | 0.923 | 0.451 [0.420, 0.490] | 0.103 | 0.146 [0.120, 0.168] | 0.382 | 0.002 | 256 |
| NB006 | `identity` | `same_checkpoint` | 5 | 1.000 | 0.007 | 0.002 | 0.004 [0.001, 0.007] | 0.003 | 0.004 [0.002, 0.006] | 0.071 | 0.003 | 256 |
| NB007 | `procrustes` | `synthetic_rotation` | 5 | 1.000 | 0.812 | 0.104 | 0.009 [0.003, 0.014] | 0.008 | 0.179 [0.128, 0.223] | 0.436 | 0.001 | 256 |
| NB008 | `ridge` | `channel_permutation` | 5 | 1.000 | 0.999 | 0.957 | 0.493 [0.441, 0.539] | 0.097 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB009 | `identity` | `independent_seed` | 5 | 1.000 | 0.002 | 0.003 | 0.006 [0.002, 0.012] | 0.002 | 0.005 [0.002, 0.008] | 0.072 | 0.003 | 256 |
| NB010 | `random_fixed` | `none` | 5 | 1.000 | 0.002 | 0.002 | 0.004 [0.002, 0.006] | 0.003 | 0.005 [0.002, 0.008] | 0.084 | 0.002 | 256 |
| NB011 | `hybrid_nmse_kl` | `sparse_surrogate` | 5 | 1.000 | 0.999 | 0.923 | 0.451 [0.420, 0.490] | 0.103 | 0.146 [0.120, 0.168] | 0.382 | 0.002 | 256 |
| NB012 | `nmse_only` | `none` | 3 | 1.000 | 0.999 | 0.922 | 0.471 [0.422, 0.523] | 0.117 | 0.150 [0.139, 0.164] | 0.367 | 0.003 | 256 |
| NB013 | `functional_kl` | `none` | 3 | 1.000 | 0.999 | 0.922 | 0.471 [0.422, 0.523] | 0.117 | 0.150 [0.139, 0.164] | 0.367 | 0.003 | 256 |
| NB014 | `hybrid_nmse_kl` | `none` | 3 | 1.000 | 0.999 | 0.922 | 0.471 [0.422, 0.523] | 0.117 | 0.150 [0.139, 0.164] | 0.367 | 0.003 | 256 |
| NB015 | `functional_stitch` | `standard_suite` | 3 | 1.000 | 0.056 | 0.007 | 0.004 [0.000, 0.012] | 0.004 | 0.160 [0.125, 0.189] | 0.390 | 0.003 | 256 |
| NB016 | `functional_stitch` | `standard_suite` | 3 | 1.000 | 0.056 | 0.007 | 0.004 [0.000, 0.012] | 0.004 | 0.160 [0.125, 0.189] | 0.390 | 0.003 | 256 |
| NB017 | `functional_stitch` | `standard_suite` | 3 | 1.000 | 0.056 | 0.007 | 0.004 [0.000, 0.012] | 0.004 | 0.160 [0.125, 0.189] | 0.390 | 0.003 | 256 |
| NB018 | `functional_stitch` | `standard_suite` | 3 | 1.000 | 0.056 | 0.007 | 0.004 [0.000, 0.012] | 0.004 | 0.160 [0.125, 0.189] | 0.390 | 0.003 | 256 |
| NB019 | `ridge` | `none` | 5 | 1.000 | 0.999 | 0.957 | 0.493 [0.441, 0.539] | 0.097 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB020 | `procrustes` | `none` | 5 | 1.000 | 0.812 | 0.104 | 0.009 [0.003, 0.014] | 0.008 | 0.179 [0.128, 0.223] | 0.436 | 0.001 | 256 |
| NB021 | `cca_whitened` | `none` | 3 | 1.000 | 0.999 | 0.922 | 0.471 [0.422, 0.523] | 0.117 | 0.150 [0.139, 0.164] | 0.367 | 0.003 | 256 |
| NB022 | `low_rank_linear` | `none` | 3 | 1.000 | 0.999 | 0.922 | 0.471 [0.422, 0.523] | 0.117 | 0.150 [0.139, 0.164] | 0.367 | 0.003 | 256 |
| NB023 | `mlp_stitcher` | `none` | 5 | 1.000 | 0.966 | 0.521 | 0.091 [0.082, 0.099] | 0.072 | 0.151 [0.122, 0.178] | 0.371 | 0.001 | 256 |
| NB024 | `residual_adapter` | `none` | 3 | 1.000 | 0.999 | 0.922 | 0.471 [0.422, 0.523] | 0.117 | 0.150 [0.139, 0.164] | 0.367 | 0.003 | 256 |
| NB025 | `relative_anchor` | `none` | 3 | 1.000 | 0.040 | 0.005 | 0.004 [0.000, 0.008] | 0.003 | 0.176 [0.131, 0.223] | 0.421 | 0.003 | 256 |
| NB028 | `cycle_consistent` | `none` | 3 | 1.000 | 0.999 | 0.922 | 0.471 [0.422, 0.523] | 0.117 | 0.150 [0.139, 0.164] | 0.367 | 0.003 | 256 |
| NB029 | `functional_stitch` | `none` | 3 | 1.000 | 0.056 | 0.007 | 0.004 [0.000, 0.012] | 0.004 | 0.160 [0.125, 0.189] | 0.390 | 0.003 | 256 |
| NB030 | `functional_kl` | `none` | 3 | 1.000 | 0.999 | 0.922 | 0.471 [0.422, 0.523] | 0.117 | 0.150 [0.139, 0.164] | 0.367 | 0.003 | 256 |
| NB031 | `invariance_aware` | `none` | 3 | 1.000 | 0.249 | 0.023 | 0.004 [0.000, 0.008] | 0.008 | 0.145 [0.119, 0.172] | 0.382 | 0.005 | 256 |
| NB037 | `identity` | `activation_patch` | 5 | 1.000 | 0.002 | 0.003 | 0.006 [0.002, 0.012] | 0.002 | 0.005 [0.002, 0.008] | 0.072 | 0.003 | 256 |
| NB038 | `ridge` | `probe_vs_consume` | 5 | 1.000 | 0.999 | 0.957 | 0.493 [0.441, 0.539] | 0.097 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB039 | `affine_iit` | `none` | 3 | 1.000 | 0.992 | 0.822 | 0.376 [0.324, 0.426] | 0.083 | 0.999 [0.996, 1.000] | 1.000 | 0.001 | 256 |
| NB040 | `affine_iit` | `random_donor` | 3 | 1.000 | 0.992 | 0.822 | 0.376 [0.324, 0.426] | 0.083 | 0.999 [0.996, 1.000] | 1.000 | 0.001 | 256 |
| NB041 | `fingerprint_match` | `none` | 3 | 1.000 | 0.999 | 0.922 | 0.471 [0.422, 0.523] | 0.117 | 0.150 [0.139, 0.164] | 0.367 | 0.003 | 256 |
| NB042 | `psi_low_rank` | `none` | 3 | 1.000 | 0.999 | 0.922 | 0.471 [0.422, 0.523] | 0.117 | 0.150 [0.139, 0.164] | 0.367 | 0.003 | 256 |
| NB046 | `iit_noninterference` | `none` | 3 | 1.000 | 0.902 | 0.333 | 0.076 [0.070, 0.082] | 0.066 | 0.999 [0.998, 1.000] | 1.000 | 0.003 | 256 |
| NB057 | `functional_stitch` | `weight_sparse_90` | 3 | 1.000 | 0.056 | 0.007 | 0.004 [0.000, 0.012] | 0.004 | 0.160 [0.125, 0.189] | 0.390 | 0.003 | 256 |
| NB063 | `sae_bottleneck` | `none` | 3 | 1.000 | 0.999 | 0.922 | 0.471 [0.422, 0.523] | 0.117 | 0.150 [0.139, 0.164] | 0.367 | 0.003 | 256 |
| NB073 | `ridge` | `read_tolerance` | 5 | 1.000 | 0.980 | 0.702 | 0.204 [0.183, 0.225] | 0.056 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB074 | `ridge` | `roundtrip_aba` | 5 | 1.000 | 0.999 | 0.957 | 0.493 [0.441, 0.539] | 0.097 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB075 | `ridge` | `teacher_forced_cmp` | 5 | 1.000 | 1.000 | 1.000 | 1.000 [1.000, 1.000] | 1.000 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB076 | `iit_depth2` | `none` | 3 | 1.000 | 0.965 | 0.504 | 0.078 [0.066, 0.094] | 0.064 | 0.999 [0.998, 1.000] | 1.000 | 0.003 | 256 |
| NB077 | `wait_cs_bridge` | `none` | 3 | 1.000 | 0.902 | 0.333 | 0.076 [0.070, 0.082] | 0.066 | 0.999 [0.998, 1.000] | 1.000 | 0.003 | 256 |
| NB079 | `denoising_projector` | `none` | 3 | 1.000 | 0.987 | 0.595 | 0.083 [0.066, 0.102] | 0.078 | 0.152 [0.104, 0.180] | 0.364 | 0.000 | 256 |
| NB082 | `affine_iit_consistency` | `none` | 3 | 1.000 | 0.997 | 0.908 | 0.417 [0.359, 0.469] | 0.103 | 0.999 [0.998, 1.000] | 0.999 | 0.000 | 256 |
| NB083 | `discrete_reset` | `none` | 3 | 1.000 | 0.010 | 0.004 | 0.003 [0.000, 0.004] | 0.005 | 0.089 [0.082, 0.098] | 0.441 | 0.003 | 1 |
| NB095 | `ridge` | `fp32_bandwidth` | 5 | 1.000 | 0.999 | 0.957 | 0.493 [0.441, 0.539] | 0.097 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB096 | `discrete_vq` | `none` | 5 | 1.000 | 0.009 | 0.005 | 0.007 [0.003, 0.011] | 0.008 | 0.085 [0.079, 0.092] | 0.443 | 0.002 | 1 |
| NB098 | `discrete_vq` | `codebook_sweep` | 3 | 1.000 | 0.010 | 0.004 | 0.004 [0.000, 0.008] | 0.007 | 0.089 [0.082, 0.098] | 0.441 | 0.003 | 1 |
| NB099 | `int8_quantized` | `none` | 3 | 1.000 | 0.999 | 0.922 | 0.471 [0.422, 0.523] | 0.117 | 0.150 [0.139, 0.164] | 0.367 | 0.003 | 64 |
| NB100 | `hybrid_residual` | `none` | 5 | 1.000 | 0.040 | 0.022 | 0.008 [0.003, 0.013] | 0.009 | 0.971 [0.963, 0.979] | 0.984 | 0.002 | 33 |
| NB109 | `ridge` | `independent_init` | 5 | 1.000 | 0.999 | 0.957 | 0.493 [0.441, 0.539] | 0.097 | 0.100 [0.074, 0.128] | 0.321 | 0.001 | 256 |
| NB112 | `affine_iit` | `disjoint_data` | 3 | 1.000 | 0.992 | 0.822 | 0.376 [0.324, 0.426] | 0.083 | 0.999 [0.996, 1.000] | 1.000 | 0.001 | 256 |
| NB113 | `affine_iit` | `hetero_width` | 3 | 1.000 | 0.992 | 0.822 | 0.376 [0.324, 0.426] | 0.083 | 0.999 [0.996, 1.000] | 1.000 | 0.001 | 256 |
| NB116 | `shared_hub_iit` | `heldout_pair` | 3 | 1.000 | 0.902 | 0.333 | 0.076 [0.070, 0.082] | 0.066 | 0.999 [0.998, 1.000] | 1.000 | 0.003 | 256 |
| NB117 | `shared_hub_iit` | `module_replacement` | 3 | 1.000 | 0.902 | 0.333 | 0.076 [0.070, 0.082] | 0.066 | 0.999 [0.998, 1.000] | 1.000 | 0.003 | 256 |
| NB125 | `affine_iit_consistency` | `chain_128` | 5 | 1.000 | 0.998 | 0.911 | 0.432 [0.392, 0.470] | 0.098 | 0.998 [0.997, 0.999] | 0.999 | 0.003 | 256 |
| NB127 | `affine_iit` | `dag_trees` | 3 | 1.000 | 0.992 | 0.822 | 0.376 [0.324, 0.426] | 0.083 | 0.999 [0.996, 1.000] | 1.000 | 0.001 | 256 |
| NB128 | `iit_noninterference` | `dag_diamonds` | 3 | 1.000 | 0.902 | 0.333 | 0.076 [0.070, 0.082] | 0.066 | 0.999 [0.998, 1.000] | 1.000 | 0.003 | 256 |
| NB135 | `affine_iit` | `private_evidence` | 5 | 1.000 | 0.993 | 0.831 | 0.363 [0.328, 0.397] | 0.091 | 0.999 [0.997, 1.000] | 1.000 | 0.002 | 256 |
| NB136 | `affine_iit` | `shuffle_zero_audit` | 5 | 1.000 | 0.003 | 0.005 | 0.006 [0.005, 0.008] | 0.005 | 0.999 [0.997, 1.000] | 1.000 | 0.002 | 256 |
| NB137 | `affine_iit` | `bridge_only_bypass` | 5 | 1.000 | 0.993 | 0.831 | 0.363 [0.328, 0.397] | 0.091 | 0.999 [0.997, 1.000] | 1.000 | 0.002 | 256 |
| NB138 | `affine_iit` | `hide_operands` | 5 | 1.000 | 0.993 | 0.831 | 0.363 [0.328, 0.397] | 0.091 | 0.999 [0.997, 1.000] | 1.000 | 0.002 | 256 |
| NB139 | `affine_iit` | `matched_capacity` | 3 | 1.000 | 0.992 | 0.822 | 0.376 [0.324, 0.426] | 0.083 | 0.999 [0.996, 1.000] | 1.000 | 0.001 | 256 |

# NCC / IPNI Experiment Summary (FV1_field_benchmark)

- **Freeze violations detected:** 0

| Exp ID | Bridge | Control | Seeds | d8 | d16 | Depth-32 Acc (95% CI) | IIA (95% CI) | DAG Acc | Zero-Shot Rep | Pred Break | Bytes |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| FV1_ENT_AFFINE_IIT | `affine_iit_consistency` | `entangled_basis` | 3 | 0.999 | 0.917 | 0.366 [0.328, 0.426] | 0.999 [0.996, 1.000] | 0.159 | 1.000 | 2.0 | 256 |
| FV1_ENT_ORACLE | `symbolic_oracle` | `entangled_basis` | 3 | 1.000 | 1.000 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 128.0 | 1 |
| FV1_ENT_RIDGE | `ridge` | `entangled_basis` | 3 | 1.000 | 0.960 | 0.503 [0.461, 0.523] | 0.132 [0.092, 0.182] | 0.134 | 1.000 | 2.0 | 256 |
| FV1_ENT_SUBSPACE_IIT | `subspace_iit_consistency` | `entangled_basis` | 3 | 1.000 | 0.880 | 0.276 [0.230, 0.324] | 1.000 [1.000, 1.000] | 0.102 | 1.000 | 2.3 | 256 |
| FV1_PERC_HYBRID | `subspace_hybrid_residual` | `private_perceptual` | 3 | 0.438 | 0.163 | 0.025 [0.020, 0.031] | 0.997 [0.996, 0.998] | 0.065 | 0.747 | 1.0 | 33 |
| FV1_PERC_ORACLE | `symbolic_oracle` | `private_perceptual` | 3 | 1.000 | 1.000 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 128.0 | 1 |
| FV1_PERC_RIDGE | `ridge` | `private_perceptual` | 3 | 0.987 | 0.866 | 0.406 [0.379, 0.461] | 0.132 [0.092, 0.182] | 0.134 | 1.000 | 2.0 | 256 |
| FV1_PERC_SUBSPACE_IIT | `subspace_iit_consistency` | `private_perceptual` | 3 | 0.996 | 0.759 | 0.145 [0.133, 0.152] | 1.000 [1.000, 1.000] | 0.064 | 1.000 | 2.0 | 256 |

# NCC / IPNI Experiment Summary (FV2_contracts_benchmark)

- **Freeze violations detected:** 0

| Exp ID | Bridge | Control | Seeds | d8 | d16 | Depth-32 Acc (95% CI) | IIA (95% CI) | DAG Acc | Zero-Shot Rep | Pred Break | Bytes |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| FV2_ENT_NCC_CONTRACT | `ncc_contract` | `entangled_basis` | 3 | 0.997 | 0.932 | 0.393 [0.359, 0.449] | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 6.0 | 256 |
| FV2_ENT_NCC_HYBRID | `ncc_hybrid_contract` | `entangled_basis` | 3 | 0.431 | 0.158 | 0.023 [0.012, 0.035] | 0.851 [0.838, 0.861] | 0.758 | 0.613 | 3.0 | 33 |
| FV2_ENT_ORACLE | `symbolic_oracle` | `entangled_basis` | 3 | 1.000 | 1.000 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 128.0 | 1 |
| FV2_ENT_PAIR_RIDGE | `ridge` | `entangled_basis` | 3 | 1.000 | 0.960 | 0.503 [0.461, 0.523] | 0.132 [0.092, 0.182] | 0.134 | 1.000 | 5.0 | 256 |
| FV2_ENT_PAIR_SUBSPACE | `subspace_iit_consistency` | `entangled_basis` | 3 | 1.000 | 0.911 | 0.285 [0.230, 0.324] | 1.000 [1.000, 1.000] | 0.094 | 1.000 | 5.0 | 256 |
| FV2_ENT_VQ16 | `discrete_vq_16` | `entangled_basis` | 3 | 0.004 | 0.007 | 0.005 [0.000, 0.008] | 0.045 [0.043, 0.047] | 0.014 | 0.009 | 1.0 | 1 |
| FV2_PERC_NCC_HYBRID | `ncc_hybrid_contract` | `private_perceptual` | 3 | 0.415 | 0.155 | 0.042 [0.035, 0.051] | 0.857 [0.848, 0.871] | 0.732 | 0.605 | 3.0 | 33 |
