#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/gatedreuse
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../../.venv/bin/python
V=go@0.0005,go@0.002,go@0.01,gc@0.002,ao@0.002,ac@0.002
for fn in "nested 8" "ops 8" "mixed 8" "nested 4" "ops 4"; do
  set -- ${=fn}
  taskset -c 0 $PY run.py $1 $2 100,101,102 $V tune
done
