#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepladder
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 2 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python validate_sep.py > validate_sep.log 2>&1
