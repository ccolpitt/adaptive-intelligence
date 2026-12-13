#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepladder
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 2 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python final.py A final_A.jsonl sep_add,sep_any,shared_wide,shared_l1 > final_A1.log 2>&1
