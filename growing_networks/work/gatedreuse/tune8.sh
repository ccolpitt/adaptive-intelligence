#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/gatedreuse
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../../.venv/bin/python
V='af@0.004@{"screen":1,"trial":25,"fallback":100};af@0.008@{"screen":1,"trial":25,"fallback":100};af@0.015@{"screen":1,"trial":25,"fallback":100};af@0.008@{"screen":1,"trial":25,"fallback":100,"n0":8};af@0.015@{"screen":1,"trial":25,"fallback":100,"n0":8};af@0.008@{"screen":1,"trial":25,"fallback":60,"n0":8}'
for fn in "nested 8" "ops 8" "mixed 8" "nested 4"; do
  set -- ${=fn}
  taskset -c 0 $PY run.py $1 $2 100,101,102 $V tune8
done
