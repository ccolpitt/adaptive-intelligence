#!/bin/bash
# usage: t.sh script.py args...   (core 7 only, one thread)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence
exec taskset -c 7 .venv/bin/python growing_networks/work/nohands/"$@"
