#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/pointer
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f p001_smallest.py > /dev/null; do sleep 20; done
for p in p004_softmax p002_mixed p003_growth p006_held_back p005_calc; do
  taskset -c 4 ../../../.venv/bin/python $p.py > ${p%%_*}.log 2>&1
done
echo chain done > chain.done
