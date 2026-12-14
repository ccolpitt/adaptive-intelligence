#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growrules
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="taskset -c 1 ../../../.venv/bin/python -W ignore"
$PY exp.py gr01 --seeds 9500 9501 9502 9503 9504 9505 9506 9507 9508 9509 > gr01.log 2>&1
$PY exp.py gr02 --seeds 9500 9501 9502 9503 9504 9505 9506 9507 > gr02.log 2>&1
$PY exp.py gr04 --seeds 9600 9601 9602 9603 9604 9605 > gr04.log 2>&1
touch chain.done
