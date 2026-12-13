#!/bin/zsh
while pgrep -f "products/run2.sh" >/dev/null; do sleep 20; done
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 3 .venv/bin/python growing_networks/work/products/pr005_parity.py > growing_networks/work/products/pr005.log 2>&1
