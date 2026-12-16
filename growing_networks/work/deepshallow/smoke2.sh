export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepshallow
taskset -c 1 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python -W ignore smoke.py add3 1 r27_grown_wd003_lock r28_grown_wd003_anchor10 r29_grown_together_lock r30_grown_wd003_overlearn_lock > smoke_b.log 2>&1
taskset -c 1 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python -W ignore smoke.py B2 2 r01_fixed r04_grown_wd003 r27_grown_wd003_lock r22_grown_wd003_revisit r20_fixed_lm >> smoke_b.log 2>&1
