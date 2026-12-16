#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence
S=13400,13401,13402,13403,13404,13405,13406,13407,13408,13409
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P="taskset -c 4 .venv/bin/python growing_networks/work/channels/run_c.py"
$P c1 right,form,full,fixed,onech $S
$P c2 right,right+f,form+f $S
$P c4 h128,h32,h16 13400,13401,13402,13403,13404
touch growing_networks/work/channels/all.done
