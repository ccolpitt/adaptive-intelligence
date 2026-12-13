#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 3 .venv/bin/python growing_networks/work/products/pr003_held_back.py > growing_networks/work/products/pr003.log 2>&1
taskset -c 3 .venv/bin/python growing_networks/work/products/pr004_found_softmax.py > growing_networks/work/products/pr004.log 2>&1
taskset -c 3 .venv/bin/python growing_networks/work/products/pr002a_diagnose.py > growing_networks/work/products/pr002a.log 2>&1
taskset -c 3 .venv/bin/python growing_networks/work/products/pr002_growth.py > growing_networks/work/products/pr002.log 2>&1
