#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/copyadapt
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
HP='{"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "frozen": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}, "copy_allmerge": {"eps": 0.5}, "copy_related": {"frac": 0.5}, "copy_related_fc": {"frac": 0.5}, "copy_frozenrel": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}}'
S=300,301,302,303,304,305,306,307,308,309
taskset -c 1 ../../../.venv/bin/python crun.py nested 4 $S s1,fresh_w,copy_related,copy_related_fc,copy_frozenrel,copy_lastlayer,copy_lastnetr less "$HP" > chain2_nested.log 2>&1
