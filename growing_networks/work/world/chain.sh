#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while kill -0 356728 2>/dev/null; do sleep 5; done
for s in w002_ladder w003_transfer w004_rollout w005_control; do
  taskset -c 4 .venv/bin/python growing_networks/work/world/$s.py > growing_networks/work/world/$s.log 2>&1
done
