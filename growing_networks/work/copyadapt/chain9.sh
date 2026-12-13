#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/copyadapt
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
HP='{"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "copy_relsub_hf_pc": {"frac": 0.5}, "copy_relsub_hf_cc_pc": {"frac": 0.5}}'
for n in 4 8 16; do taskset -c 1 ../../../.venv/bin/python crun.py ops $n 300,301,302,303,304 fresh_w,copy_relsub_hf_pc,copy_relsub_hf_cc_pc pc "$HP" > chain9_ops$n.log 2>&1; done
taskset -c 1 ../../../.venv/bin/python crun.py nested 4 300,301,302,303,304 fresh_w,copy_relsub_hf_pc,copy_relsub_hf_cc_pc pc "$HP" > chain9_nested.log 2>&1
taskset -c 1 ../../../.venv/bin/python crun.py ladder 16 300,301,302,303,304 fresh_w,copy_relsub_hf_pc,copy_relsub_hf_cc_pc pc "$HP" > chain9_lad.log 2>&1
