#!/bin/bash
H=/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/oneprogram
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$H"
for w in brackets ladder chain; do
taskset -c 4 /local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python exp7.py $w $(seq -s, 12430 12439) $H/rows7_$w.json
done
touch $H/run7.done
