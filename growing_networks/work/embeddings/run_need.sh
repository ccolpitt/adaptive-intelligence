#!/bin/bash
H=/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/embeddings
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$H"
taskset -c 3 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python need.py "$1" "$H/rows_need.json" >> "$H/run_need.log" 2>&1
echo done > "$H/run_need.done"
