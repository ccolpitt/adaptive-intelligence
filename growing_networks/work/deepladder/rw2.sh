#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepladder
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 2 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python sweep_wide2.py > sweep_wide2.log 2>&1
