#!/bin/bash
# run_main.sh <arms|all> <seed range> : logical core 3, one thread; rows go to growing_networks/work/embeddings/rows_main.json
H=/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/embeddings
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$H"
taskset -c 3 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python run_main.py "$1" "$2" "$H/rows_main.json" >> "$H/run_main.log" 2>&1
echo done > "$H/run_main.done"
