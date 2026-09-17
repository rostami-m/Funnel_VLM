# Running the code

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

## Check the environment

```bash
python scripts/check_env.py
```

## Run a smoke test

```bash
bash scripts/smoke_test.sh
```

## Run experiments

Run the complete experiment grid locally:

```bash
scripts/run_shard.sh 0 1
```

Run one experiment:

```bash
EXP=funnel scripts/run_shard.sh 0 1
```

Split a run across shards:

```bash
runner/launch.sh --backend local --shards 8 --jobs 2
```

Use a different output directory:

```bash
RESULTS_DIR=./results_regen scripts/run_shard.sh 0 1
```

## Collect outputs

```bash
bash scripts/collect.sh
```
