#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="taskset -c 1 .venv/bin/python -W ignore growing_networks/work/durable"
D=growing_networks/work/durable
A=a,b25,b100,c25,d10,d30,e
$PY/run.py $D/dp005.json full bank 16 12100-12109 $A '{"grow":4,"win":30}' > $D/dp005.log 2>&1
$PY/run.py $D/dp006.json two bank 16 12100-12109 $A '{"grow":4,"win":30}' 0.02 12 a > $D/dp006.log 2>&1
$PY/hyper.py $D/dp007.json 12150-12154 > $D/dp007.log 2>&1
touch $D/go3.done
