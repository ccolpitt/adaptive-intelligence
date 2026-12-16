cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/frequency
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 5 ../../../.venv/bin/python f23_uneven_stream.py --dry --seeds 12590 --K 16 > f23_dry.log 2>&1
taskset -c 5 ../../../.venv/bin/python f001_growth.py > f001.log 2>&1
