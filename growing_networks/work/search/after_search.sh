#!/bin/sh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/search
while [ ! -f out3/p0_c39.npz ] || [ ! -f out3/p1_c39.npz ]; do sleep 10; done
pkill -f "search3.py 0 0 50 500"; pkill -f "search3.py 1 0 50 500"
sleep 2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
mkdir -p out3/x; mv out3/p0_c4[0-9].npz out3/p1_c4[0-9].npz out3/x/ 2>/dev/null
taskset -c 7 $PY stage3.py 0 1,2 400 > st3_p0.out 2>&1 &
taskset -c 15 $PY stage3.py 1 3,4 400 > st3_p1.out 2>&1 &
wait
taskset -c 7 $PY final3.py a final3_a.json > final3_a.out 2>&1 &
taskset -c 15 $PY final3.py b final3_b.json > final3_b.out 2>&1 &
wait
