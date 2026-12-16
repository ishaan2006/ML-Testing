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
