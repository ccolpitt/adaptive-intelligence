#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f "l6_chain2" > /dev/null; do sleep 20; done
R() { taskset -c 4 .venv/bin/python growing_networks/work/ladder/l6_run.py "$@"; }
R 201 climbc:all:all
R 200,201,202,203,204,205,206,207,208,209 climbc:8:8 climbnc:8:8
R 200,201,202,203,204,205,206,207,208,209 climb:all:all
