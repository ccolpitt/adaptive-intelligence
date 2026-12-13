#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growshared
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -c 0 ../../../.venv/bin/python -W ignore final.py nested 700,701,702,703,704,705,706,707,708,709 $KIROCREW_SCRATCH/repro_nested.json fresh_w,fixed,sep_g,all1,grp,all1_g1,all1_g4,all1_half,sep_g_g1,sep_g_g4,sep_g_half > repro_nested.log 2>&1
taskset -c 0 ../../../.venv/bin/python -W ignore ../copyadapt/ladder_ref.py 800,801,802,803,804,805,806,807,808,809 ladder_ref_dl_rows.jsonl > ladder_ref.log 2>&1
