#!/bin/bash
H=/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/recheck
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $H
for e in k1 e1 l4; do
  taskset -c 9 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python rc.py $e 13790 $KIROCREW_SCRATCH/pilot_$e.json 2>&1 | tail -3
done
