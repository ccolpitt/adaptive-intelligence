export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepshallow
taskset -c 1 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python -W ignore smoke.py add3 1 > smoke_add3.log 2>&1
