#!/bin/sh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/search
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
for ph in search stage final; do
  taskset -c 7 $PY s202.py $ph 0 > s202_${ph}_p0.out 2>&1 &
  taskset -c 15 $PY s202.py $ph 1 > s202_${ph}_p1.out 2>&1 &
  wait
  date -u
done
