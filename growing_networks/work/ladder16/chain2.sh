#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/ladder16
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../../.venv/bin/python
for v in layer1 main every random privhead; do taskset -c 0 $PY sweep_shared.py $v > sweep_shared_$v.log 2>&1; done
for pf in 0.5 1.0; do PF=$pf taskset -c 0 $PY sweep_sep.py > sweep_sep_pf$pf.log 2>&1; done
for v in prod50 prod100; do taskset -c 0 $PY sweep_shared.py $v > sweep_shared_$v.log 2>&1; done
echo chain2 done > chain2.done
