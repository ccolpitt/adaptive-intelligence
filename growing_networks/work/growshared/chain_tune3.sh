#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growshared
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
FAM=nested TUNE=600,601,602,603,604,605,606,607 taskset -c 0 ../../../.venv/bin/python -W ignore sweep.py n cfg13.jsonl > sweep_n_nested.log 2>&1
