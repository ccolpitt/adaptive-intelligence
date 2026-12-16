#!/bin/bash
# usage: pin.sh script.py [args]  (run from growing_networks/work/searchrules; core 0 only)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec taskset -c 0 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python -W ignore "$@"
