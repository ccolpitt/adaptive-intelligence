#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growprune
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 1 ../../../.venv/bin/python -u -W ignore sq6.py > gp06.log 2>&1
taskset -c 1 ../../../.venv/bin/python -u -W ignore par4.py > gp08.log 2>&1
echo done > chain3.done
