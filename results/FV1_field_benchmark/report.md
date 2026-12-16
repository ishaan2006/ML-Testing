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
