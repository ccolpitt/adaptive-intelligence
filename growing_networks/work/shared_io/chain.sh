#!/bin/sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence
while kill -0 3921493 2>/dev/null; do sleep 10; done
PY=.venv/bin/python; D=growing_networks/work/shared_io
taskset -c 11 $PY $D/e4_twoskills.py > $D/e4.log 2>&1
taskset -c 11 $PY $D/e3_sequential.py > $D/e3.log 2>&1
taskset -c 11 $PY $D/e2_mastery.py --setting named > $D/e2_named.log 2>&1
taskset -c 11 $PY $D/e2_mastery.py --setting pool > $D/e2_pool.log 2>&1
