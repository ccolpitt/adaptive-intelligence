#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/copyadapt
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
HP='{"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "frozen": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}, "copy_allmerge": {"eps": 0.5}}'
S=300,301,302,303,304,305,306,307,308,309
P="taskset -c 1 ../../../.venv/bin/python crun.py"
$=P nested 4 $S s1,fresh_w,shared,frozen,copy_all,copy_allhidden,copy_lastnet,copy_allmerge main "$HP" > chain1_nested.log 2>&1
$=P shuf 4 $S fresh_w,copy_all main "$HP" > chain1_shuf.log 2>&1
$=P shufv 4 $S fresh_w,copy_all main "$HP" > chain1_shufv.log 2>&1
