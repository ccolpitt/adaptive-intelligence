#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/copyadapt
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 1 ../../../.venv/bin/python verify.py 900,901,902,903,904 > chain7_verify.log 2>&1
HP='{"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "frozen": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}, "copy_allmerge": {"eps": 0.5}, "copy_related": {"frac": 0.5}, "copy_relsub": {"frac": 0.5}}'
taskset -c 1 ../../../.venv/bin/python crun.py nested 4 300,301,302,303,304,305,306,307,308,309 fresh_w,shared,frozen,copy_all,copy_allmerge,copy_related,copy_relsub final "$HP" > chain7_final.log 2>&1
