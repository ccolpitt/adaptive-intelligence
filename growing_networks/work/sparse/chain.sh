#!/bin/zsh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence
taskset -c 1 .venv/bin/python growing_networks/work/sparse/sp002_watching.py > growing_networks/work/sparse/sp002.log 2>&1
taskset -c 1 .venv/bin/python growing_networks/work/sparse/sp003_sequence.py > growing_networks/work/sparse/sp003.log 2>&1
