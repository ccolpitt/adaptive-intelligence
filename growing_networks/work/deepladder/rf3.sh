#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepladder
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
taskset -c 2 $PY final.py B final_B.jsonl sep_add,sep_any,shared_wide,shared_l1,shared_l2_00,shared_l2_01 > final_B.log 2>&1
