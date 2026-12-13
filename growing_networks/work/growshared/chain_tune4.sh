#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growshared
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
while kill -0 $(cat sweep_o.pid) 2>/dev/null; do sleep 3; done
FAM=ladder TUNE=600,601,602,603,604,605,606,607 taskset -c 0 ../../../.venv/bin/python -W ignore sweep.py s cfg18.jsonl > sweep_s_ladder.log 2>&1
