#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/gatedreuse
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../../.venv/bin/python
V='ap@0.02@{"screen":1,"trial":60,"lamn":0.05,"ramp":60,"fallback":150};ap@0.02@{"screen":1,"trial":60,"lamn":0.1,"ramp":60,"fallback":150};ap@0.05@{"screen":1,"trial":60,"lamn":0.1,"ramp":60,"fallback":150};ap@0.02@{"screen":1,"trial":100,"lamn":0.1,"ramp":100,"fallback":150}'
for fn in "ops 8" "nested 8" "mixed 8" "nested 4"; do
  set -- ${=fn}
  taskset -c 0 $PY run2.py $1 $2 100,101,102 $V tune15
done
