#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/squeeze
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while [ ! -f results/chain2.done ]; do sleep 10; done
taskset -c 3 ../../../.venv/bin/python -W ignore exp.py sq008 > results/sq008.log 2>&1
echo done > results/chain3.done
