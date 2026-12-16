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
