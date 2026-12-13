#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/ladder16
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../../.venv/bin/python
taskset -c 0 $PY sweep_sep.py > sweep_sep2.log 2>&1
for v in main layer1 every random; do taskset -c 0 $PY sweep_shared.py $v > sweep_shared_$v.log 2>&1; done
