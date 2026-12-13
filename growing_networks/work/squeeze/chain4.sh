#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/squeeze
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 3 ../../../.venv/bin/python -W ignore exp.py sq009 > results/sq009.log 2>&1
echo done > results/chain4.done
