# NCC / IPNI Experiment Summary

- **Freeze violations detected:** 0

| Exp ID | Bridge | Control | Seeds | Depth-1 Acc | Depth-32 Acc (95% CI) | IIA (95% CI) | Non-Desc Pres | Bypass Acc | Bytes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| P001_FUNC | `functional_stitch` | `none` | 3 | 1.000 | 0.001 [0.000, 0.004] | 0.171 [0.133, 0.234] | 0.406 | 0.000 | 256 |
| P001_IIT | `iit_noninterference` | `none` | 3 | 1.000 | 0.086 [0.066, 0.105] | 1.000 [1.000, 1.000] | 1.000 | 0.003 | 256 |
| P001_ORACLE | `symbolic_oracle` | `none` | 3 | 1.000 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 | 0.005 | 1 |
| P001_PROCRUSTES | `procrustes` | `none` | 3 | 1.000 | 0.009 [0.000, 0.020] | 0.193 [0.109, 0.254] | 0.461 | 0.000 | 256 |
| P001_RIDGE | `ridge` | `none` | 3 | 1.000 | 0.503 [0.461, 0.523] | 0.078 [0.066, 0.086] | 0.299 | 0.000 | 256 |
| P001_UNALIGNED | `identity` | `independent_seed` | 3 | 1.000 | 0.004 [0.000, 0.008] | 0.003 [0.000, 0.008] | 0.040 | 0.004 | 256 |
