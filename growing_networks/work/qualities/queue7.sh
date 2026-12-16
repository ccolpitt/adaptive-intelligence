#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/qualities
while [ ! -f q05.done ]; do sleep 20; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 3 ../../../.venv/bin/python -W ignore reader_check.py --seeds $(seq 12370 12379) --out q07 > q07.log 2>&1
echo done > q07.done
