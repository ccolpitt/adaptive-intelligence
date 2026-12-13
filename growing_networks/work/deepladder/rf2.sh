#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepladder
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 2 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python final.py A final_A.jsonl shared_l2_00,shared_l2_0h,shared_l2_01,shared_l2_hh,shared_asym > final_A2.log 2>&1
