#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec taskset -c 3 .venv/bin/python growing_networks/work/products/pr001_two_layers.py >> growing_networks/work/products/pr001.log 2>&1
