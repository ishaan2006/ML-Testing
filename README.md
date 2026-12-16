# Causally Composable Neural Interfaces (NCC / IPNI)

Executable experiment harness for **Neural Computational Contracts (NCC)** and **Intervention-Preserving Neural Interfaces (IPNI)** on ASU Sol.

## Directory Layout

```text
ncc-ipni/
  README.md
  pyproject.toml
  scripts/
    setup_sol.sh          # One-time Sol scratch symlinks & mamba environment setup
    generate_manifest.py  # Deterministic JSONL generator for P001 and NB001-NB150
    launch_sweep.py       # Two-stage SLURM array submitter (or --local runner)
    aggregate.py          # Freeze-hash verifier & 95% bootstrap CI report generator
  src/ncc/
    __init__.py
    train/
      __init__.py
      run.py              # Single-task worker: specialist caching, bridge fit, rollouts, IIA
  slurm/
    pilot.sbatch          # Standalone Pilot P001 SLURM array script
    sweep.sbatch          # General offset-indexed SLURM array worker for any manifest
  tests/
    test_smoke.py         # End-to-end determinism, freeze-hash, and IIA smoke test
```

## Quickstart on ASU Sol

1. **Bootstrap environment and `/scratch` symlinks (run on login or `lightwork` interactive node):**
   ```bash
   cd ~/ncc-ipni
   bash scripts/setup_sol.sh
   module load mamba/latest && source activate ncc
   ```

2. **Generate the Pilot P001 manifest (or `--mode p0`, `--mode p0_p1`, `--mode all`):**
   ```bash
   python scripts/generate_manifest.py --mode pilot --output configs/experiments/pilot.jsonl
   ```

3. **Smoke-test on an interactive GPU node (never run training on login nodes):**
   ```bash
   interactive -p htc -q public -c 4 -G 1 -t 00:30:00
   cd ~/ncc-ipni && module load mamba/latest && source activate ncc
   python scripts/launch_sweep.py --manifest configs/experiments/pilot.jsonl --local
   exit
   ```

4. **Launch chained Stage-0 (specialist bank) -> Stage-1 (bridges & interventions) arrays:**
   ```bash
   python scripts/launch_sweep.py \
       --manifest configs/experiments/pilot.jsonl \
       --partition htc \
       --qos public \
       --gpu 1 \
       --max-concurrent 8
   myjobs
   ```

5. **Aggregate metrics and back up results off `/scratch`:**
   ```bash
   python scripts/aggregate.py
   mkdir -p ~/ncc-ipni/results_backup
   cp -r artifacts/metrics/* ~/ncc-ipni/results_backup/
   ```
