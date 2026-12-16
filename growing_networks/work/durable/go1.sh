#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="taskset -c 1 .venv/bin/python -W ignore growing_networks/work/durable/run.py"
$PY growing_networks/work/durable/dp001.json full ladder 40 12100-12109 a,b25,b100,c25,d10,d30,e > growing_networks/work/durable/dp001.log 2>&1
$PY growing_networks/work/durable/dp002.json two ladder 40 12100-12109 a,b25,b100,c25,d10,d30,e > growing_networks/work/durable/dp002.log 2>&1
touch growing_networks/work/durable/go1.done
