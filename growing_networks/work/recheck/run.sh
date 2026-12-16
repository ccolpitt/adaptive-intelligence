#!/bin/bash
# run.sh <exp> <seeds comma> : pinned to logical core 9, one thread; rows go to growing_networks/work/recheck/rows_<exp>.json
H=/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/recheck
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$H"
taskset -c 9 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python rc.py "$1" "$2" "$H/rows_$1.json"
