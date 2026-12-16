#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/embeddings
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 3 ../../../.venv/bin/python run_main.py all 13390-13390 $KIROCREW_SCRATCH/pilot.json > $KIROCREW_SCRATCH/pilot.log 2>&1
