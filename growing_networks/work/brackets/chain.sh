#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/brackets
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
taskset -c 0 $PY b002_which_inputs.py > b002.log 2>&1
taskset -c 0 $PY b003_reuse.py 24 B2 > b003_B2.log 2>&1
taskset -c 0 $PY b003_reuse.py 28 B3 > b003_B3.log 2>&1
for p in "2 1" "1 2"; do
  taskset -c 0 $PY b004_held_back.py B2 24 $p >> b004.log 2>&1
  taskset -c 0 $PY b004_held_back.py B3 28 $p >> b004.log 2>&1
done
TASKS=B1,B2,B3 taskset -c 0 $PY b001_smallest.py pre > b005.log 2>&1
