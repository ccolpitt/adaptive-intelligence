#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 1 .venv/bin/python -W ignore growing_networks/work/growrules/exp.py gr01 --seeds 9700 9701 9702 --tag verify --tasks calc B1 --kinds p > growing_networks/work/growrules/verify.log 2>&1
touch growing_networks/work/growrules/verify.done
