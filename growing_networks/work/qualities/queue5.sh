#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/qualities
while [ ! -f q04.done ]; do sleep 20; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 3 ../../../.venv/bin/python -W ignore exp.py run --out q05 --seeds $(seq 12300 12309) --ways control_grown_shuffled_related > q05.log 2>&1
echo done > q05.done
