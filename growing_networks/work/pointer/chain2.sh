#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/pointer
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while [ ! -f chain.done ]; do sleep 20; done
taskset -c 4 ../../../.venv/bin/python p007_mixed_control.py > p007.log 2>&1
echo done > chain2.done
