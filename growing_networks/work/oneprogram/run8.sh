#!/bin/bash
H=/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/oneprogram
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$H"
taskset -c 4 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python exp8.py $(seq -s, 12440 12449) $H/rows8_brackets.json
touch $H/run8.done
