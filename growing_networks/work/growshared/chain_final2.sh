#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growshared
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -c 0 ../../../.venv/bin/python -W ignore final.py nested 800,801,802,803,804,805,806,807,808,809 rows_final2_nested.json fresh_w,sep_g,all1,grp 2 > final2_nested.log 2>&1
taskset -c 0 ../../../.venv/bin/python -W ignore final.py ladder 800,801,802,803,804,805,806,807,808,809 rows_final2_ladder.json fresh_w,sep_g,all1,grp 2 > final2_ladder.log 2>&1
