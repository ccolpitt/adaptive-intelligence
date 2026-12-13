#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/ladder16
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../../.venv/bin/python
taskset -c 0 $PY sweep_shared.py privhead > sweep_shared_privhead.log 2>&1
taskset -c 0 $PY final.py random,privhead > final3.log 2>&1
for pf in 0.5 1.0; do
  PF=$pf taskset -c 0 $PY sweep_sep.py > sweep_sep_pf$pf.log 2>&1
  taskset -c 0 $PY validate.py $pf > validate_pf$pf.log 2>&1
done
for v in prod50 prod100; do taskset -c 0 $PY sweep_shared.py $v > sweep_shared_$v.log 2>&1; done
taskset -c 0 $PY final_prod.py > final_prod.log 2>&1
echo done > chain5.done
