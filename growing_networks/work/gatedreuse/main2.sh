#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/gatedreuse
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../../.venv/bin/python
V='af@0.02@{"screen":1,"trial":60,"lamn":0.1,"ramp":60,"fallback":150,"ngstart":3.0,"nlr":0.05}'
SEEDS=${1:-200,201,202,203,204,205,206,207,208,209}
TAG=${2:-main2}
for fn in "nested 8" "nested 4" "mixed 8" "ops 8"; do
  set -- ${=fn}
  taskset -c 0 $PY run2.py $1 $2 $SEEDS $V $TAG
done
echo ALLDONE
