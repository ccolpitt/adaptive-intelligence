#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="taskset -c 1 .venv/bin/python -W ignore growing_networks/work/durable/run.py"
D=growing_networks/work/durable
A=a,b25,b100,c25,d10,d30,e
$PY $D/dp003.json two ladder 40 12100-12109 $A '{}' 0.02 8 a > $D/dp003.log 2>&1
$PY $D/dp004.json two ladder 40 12100-12109 $A '{}' 0.02 12 a > $D/dp004.log 2>&1
touch $D/go2.done
