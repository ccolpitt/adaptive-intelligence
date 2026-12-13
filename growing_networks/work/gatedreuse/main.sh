#!/bin/zsh
# registered runs: seeds 200-209, six gated settings, all families and sizes. Resumable.
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/gatedreuse
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../../.venv/bin/python
S='{"screen":1,"trial":25}'
V="af@0.002@$S;af@0.008@$S;af@0.03@$S;gf@0.002@$S;gf@0.03@$S;ac@0.002"
SEEDS=200,201,202,203,204,205,206,207,208,209
for fn in "nested 4" "nested 8" "ops 4" "mixed 8" "ops 8" "nested 2" "ops 2" "mixed 4" "skills 4" "skills 8" "mixed 16" "ops 16" "skills 16"; do
  set -- ${=fn}
  taskset -c 0 $PY run.py $1 $2 $SEEDS $V main
done
echo ALLDONE
