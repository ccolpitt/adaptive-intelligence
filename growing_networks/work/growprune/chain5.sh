#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growprune
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while [ ! -f chain4.done ]; do sleep 20; done
taskset -c 1 ../../../.venv/bin/python -u -W ignore exp.py gp10 > gp10.log 2>&1
echo done > chain5.done
