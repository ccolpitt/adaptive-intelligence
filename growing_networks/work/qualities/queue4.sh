#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/qualities
while kill -0 $(cat q02.pid) 2>/dev/null; do sleep 20; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 3 ../../../.venv/bin/python -W ignore exp.py run --out q04 --seeds $(seq 12350 12369) > q04.log 2>&1
echo done > q04.done
