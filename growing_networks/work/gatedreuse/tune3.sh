#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/gatedreuse
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../../.venv/bin/python
V='gf@0.002@{"screen":1,"trial":10};gf@0.002@{"screen":1,"trial":25};gf@0.0005@{"screen":1,"trial":25};af@0.002@{"screen":1,"trial":25};af@0.002@{"screen":1,"trial":10}'
for fn in "nested 8" "ops 8" "mixed 8" "nested 4" "ops 4"; do
  set -- ${=fn}
  taskset -c 0 $PY run.py $1 $2 100,101,102 $V tune3
done
