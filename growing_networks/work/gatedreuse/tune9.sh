#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/gatedreuse
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../../.venv/bin/python
V='as@0@{"screen":1,"trial":25,"plam":0.005};as@0@{"screen":1,"trial":25,"plam":0.02};as@0@{"screen":1,"trial":25,"plam":0.05};gs@0@{"screen":1,"trial":25,"plam":0.02};gs@0@{"screen":1,"trial":25,"plam":0.05}'
for fn in "nested 8" "ops 8" "mixed 8" "nested 4"; do
  set -- ${=fn}
  taskset -c 0 $PY run.py $1 $2 100,101,102 $V tune9
done
