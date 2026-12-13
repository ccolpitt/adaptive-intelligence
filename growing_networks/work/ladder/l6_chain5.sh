#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f "l6_chain4|l6_chain3" > /dev/null; do sleep 20; done
taskset -c 4 .venv/bin/python growing_networks/work/ladder/l6_run.py 300,301,302 climbnc:4:4 climbnc:8:8 > growing_networks/work/ladder/l6_chain5.log 2>&1
