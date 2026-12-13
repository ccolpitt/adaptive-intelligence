#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/gatedreuse
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../../.venv/bin/python
V='af@0.008@{"screen":1,"trial":25,"qtrial":128};af@0.03@{"screen":1,"trial":25,"qtrial":128};af@0.008@{"screen":1,"trial":25,"qtrial":512};af@0.03@{"screen":1,"trial":25,"qtrial":512};af@0.1@{"screen":1,"trial":25,"qtrial":512}'
for fn in "nested 8" "ops 8" "mixed 8" "nested 4"; do
  set -- ${=fn}
  taskset -c 0 $PY run.py $1 $2 100,101,102 $V tune10
done
