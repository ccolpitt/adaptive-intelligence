#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/gatedreuse
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../../.venv/bin/python
V='af@0.02@{"screen":1,"trial":60,"lamn":0.05,"ramp":60,"fallback":150,"ngstart":3.0,"nlr":0.05};af@0.02@{"screen":1,"trial":60,"lamn":0.1,"ramp":60,"fallback":150,"ngstart":3.0,"nlr":0.05};af@0.05@{"screen":1,"trial":60,"lamn":0.1,"ramp":60,"fallback":150,"ngstart":3.0,"nlr":0.05};af@0.03@{"screen":1,"trial":60,"lamn":0.2,"ramp":60,"fallback":150,"ngstart":3.0,"nlr":0.05}'
for fn in "ops 8" "nested 8" "mixed 8" "nested 4"; do
  set -- ${=fn}
  taskset -c 0 $PY run2.py $1 $2 100,101,102 $V tune16
done
