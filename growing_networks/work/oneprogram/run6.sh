#!/bin/bash
H=/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/oneprogram
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$H"
taskset -c 4 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python exp6.py ladder $(seq -s, 12410 12419) $H/rows6_ladder.json
taskset -c 4 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python exp6.py brackets $(seq -s, 12400 12409) $H/rows6_brackets.json
touch $H/run6.done
