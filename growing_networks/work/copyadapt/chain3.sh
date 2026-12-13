#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/copyadapt
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
HP='{"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "frozen": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}, "copy_related": {"frac": 0.5}, "copy_related_fc": {"frac": 0.5}, "copy_frozenrel": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}}'
taskset -c 1 ../../../.venv/bin/python crun.py ladder 16 300,301,302,303,304,305,306,307,308,309 fresh_w,frozen,copy_frozenrel,copy_related,copy_related_fc lad "$HP" > chain3_lad.log 2>&1
taskset -c 1 ../../../.venv/bin/python ladder_ref.py 300,301,302,303,304,305,306,307,308,309 cache/ladder_ref_rows.jsonl > chain3_ref.log 2>&1
taskset -c 1 ../../../.venv/bin/python crun.py ladder 16 300,301,302 copy_allhidden,copy_lastnetr lad "$HP" > chain3_lad2.log 2>&1
