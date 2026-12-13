#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while [ ! -f growing_networks/work/parts/chain3.done ]; do sleep 10; done
taskset -c 2 .venv/bin/python growing_networks/work/parts/run_trial.py > growing_networks/work/parts/trial.log 2>&1
echo finished > growing_networks/work/parts/chain4.done
