#!/bin/bash
# run.sh <set> <seeds comma> : pinned to logical core 4, one thread; rows go to growing_networks/work/oneprogram/rows_<set>.json
H=/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/oneprogram
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$H"
taskset -c 4 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python exp.py "$1" "$2" "$H/rows_$1.json"
