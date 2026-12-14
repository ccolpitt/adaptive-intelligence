#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growrules
while [ ! -f chain.done ]; do sleep 20; done
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 1 ../../../.venv/bin/python -W ignore exp.py gr05 --seeds 9600 9601 9602 9603 9604 9605 > gr05.log 2>&1
touch chain2.done
