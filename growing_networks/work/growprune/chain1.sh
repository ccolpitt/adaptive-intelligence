#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growprune
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for e in gp01 gp02 gp03 gp04; do
  taskset -c 1 ../../../.venv/bin/python -W ignore exp.py $e > $e.log 2>&1
done
echo done > chain1.done
