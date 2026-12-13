#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/copyadapt
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
HP='{"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "copy_relsub": {"frac": 0.5}}'
S=300,301,302,303,304,305,306,307,308,309
taskset -c 1 ../../../.venv/bin/python crun.py nested 4 $S fresh_w,s1,copy_relsub relsub "$HP" > chain4_nested.log 2>&1
taskset -c 1 ../../../.venv/bin/python crun.py ladder 16 $S fresh_w,copy_relsub relsub "$HP" > chain4_lad.log 2>&1
HP2='{"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "frozen": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}, "copy_related": {"frac": 0.5}, "copy_relsub": {"frac": 0.5}, "copy_related_fc": {"frac": 0.5}, "copy_frozenrel": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}}'
for n in 4 8 16; do
taskset -c 1 ../../../.venv/bin/python crun.py ops $n 300,301,302,303,304 s1,fresh_w,copy_related,copy_relsub,copy_related_fc,copy_frozenrel,copy_lastlayer unrel "$HP2" > chain4_ops$n.log 2>&1
done
taskset -c 1 ../../../.venv/bin/python crun.py ops 4 300,301,302,303,304 copy_allhidden unrel "$HP2" > chain4_ops4b.log 2>&1
taskset -c 1 ../../../.venv/bin/python crun.py ops 8 300,301,302 copy_allhidden unrel "$HP2" > chain4_ops8b.log 2>&1
