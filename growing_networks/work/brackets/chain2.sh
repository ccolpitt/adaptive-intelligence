#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/brackets
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
while kill -0 3997900 2>/dev/null; do sleep 10; done
rm -f b004.log
taskset -c 0 $PY b004_held_back.py B2 24 2 1 >> b004.log 2>&1
taskset -c 0 $PY b004_held_back.py B3 28 2 1 >> b004.log 2>&1
taskset -c 0 $PY b004_held_back.py B2 24 1 2 >> b004.log 2>&1
taskset -c 0 $PY b004_held_back.py B3 28 1 2 >> b004.log 2>&1
taskset -c 0 $PY b003c_control.py 24 B2 > b003c_B2.log 2>&1
taskset -c 0 $PY b003c_control.py 28 B3 > b003c_B3.log 2>&1
