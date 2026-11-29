#!/usr/bin/env bash
# Reproduces the main table, ablation, sensitivity, failure analysis and figures.
# Usage: bash run_all.sh            (seeds from SEEDS env var, default "0")
#        SEEDS="0 1 2" JOBS=3 bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
SEEDS=${SEEDS:-0}
JOBS=${JOBS:-3}
mkdir -p results logs
echo "== P34 run_all | seeds: $SEEDS | jobs: $JOBS | $(date)" | tee logs/run_all.log
$PY -c "import torch,platform;print('python',platform.python_version(),'torch',torch.__version__,'cuda',torch.cuda.is_available(),'cpu',platform.processor())" | tee -a logs/run_all.log
echo "== 1. metric sanity checks (C1,C2,C3,C6)" | tee -a logs/run_all.log
$PY src/sanity.py 2>&1 | tee -a logs/run_all.log
echo "== 2. training grid: arms A1,A2,A3,A3o,A4 x 4 folds x seeds" | tee -a logs/run_all.log
$PY src/run_grid.py --arms A1 A2 A3 A3o A4 --folds 0 1 2 3 --seeds $SEEDS --jobs $JOBS 2>&1 | tee -a logs/run_all.log
echo "== 2b. official-code check (needs third_party/, see README)" | tee -a logs/run_all.log
[ -d third_party/clDice ] && $PY src/verify_official.py 2>&1 | tee -a logs/run_all.log || echo "third_party/ missing - skipped"
echo "== 3. aggregate -> results/tables" | tee -a logs/run_all.log
$PY src/aggregate.py 2>&1 | tee -a logs/run_all.log
echo "== 4. failure analysis -> figures/overlays" | tee -a logs/run_all.log
$PY src/failure.py 2>&1 | tee -a logs/run_all.log
echo "== done $(date)" | tee -a logs/run_all.log
