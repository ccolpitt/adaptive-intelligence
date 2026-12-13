#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growprune
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 1 ../../../.venv/bin/python -u -W ignore big.py > gp05.log 2>&1
taskset -c 1 ../../../.venv/bin/python -u -W ignore seq.py > gp07.log 2>&1
echo done > chain2.done
