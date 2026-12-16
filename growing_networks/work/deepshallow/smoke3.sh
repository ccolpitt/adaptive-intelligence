export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepshallow
for tk in "add3 1" "B2 2" "count6 3" "sub3 4"; do taskset -c 1 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python -W ignore smoke.py $tk r04_grown_wd003 r31_grown_wd003_range r32_grown_wd003_range_lock r33_fixed_range; done > smoke_c.log 2>&1
