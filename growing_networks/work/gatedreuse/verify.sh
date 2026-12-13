#!/bin/zsh
# usage: zsh verify.sh [seeds, default 900,901,902]. Writes only cache/rows_verify*_*.json (not the registered files). Prints ratios to S1.
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/gatedreuse
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../../.venv/bin/python
SEEDS=${1:-900,901,902}
S='{"screen":1,"trial":25}'
P='af@0.02@{"screen":1,"trial":60,"lamn":0.1,"ramp":60,"fallback":150,"ngstart":3.0,"nlr":0.05}'
for fn in "nested 8" "ops 8"; do
  set -- ${=fn}
  taskset -c 0 $PY run.py $1 $2 $SEEDS "af@0.002@$S;af@0.03@$S" verify
  taskset -c 0 $PY run2.py $1 $2 $SEEDS "$P" verify2
done
