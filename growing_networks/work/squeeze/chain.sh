#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/squeeze
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for e in sq001 sq002 sq003 sq004 sq005; do
  taskset -c 3 ../../../.venv/bin/python -W ignore exp.py $e > results/$e.log 2>&1
done
echo done > results/chain.done
