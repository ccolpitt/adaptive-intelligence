#!/bin/bash
# run_informs.sh <seed range> : logical core 3, one thread
H=/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/embeddings
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$H"
taskset -c 3 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python informs.py "$1" "$H/rows_informs.json" >> "$H/run_informs.log" 2>&1
echo done > "$H/run_informs.done"
