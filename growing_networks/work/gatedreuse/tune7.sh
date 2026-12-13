#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/gatedreuse
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../../.venv/bin/python
V='as@0.03@{"screen":1,"trial":25,"fallback":100};as@0.03@{"screen":1,"trial":25,"fallback":100,"n0":4};as@0.1@{"screen":1,"trial":25,"fallback":100,"n0":4};gs@0.03@{"screen":1,"trial":25,"fallback":100,"n0":4};gs@0.1@{"screen":1,"trial":25,"fallback":100,"n0":4};as@0.03@{"screen":1,"trial":25,"fallback":100,"n0":8}'
for fn in "nested 8" "ops 8" "mixed 8" "nested 4"; do
  set -- ${=fn}
  taskset -c 0 $PY run.py $1 $2 100,101,102 $V tune7
done
