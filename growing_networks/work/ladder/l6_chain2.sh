#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f l6_chain.sh > /dev/null; do sleep 20; done
R() { taskset -c 4 .venv/bin/python growing_networks/work/ladder/l6_run.py "$@"; }
R 300,301,302 alone:flat:ce:20000 alone:deep:ce:20000 climbn:8:8 climbn:16:16 climbn:8:all shared:8:8
R 200,201,202,203,204,205,206,207,208,209 alone:flat:ce:20000 alone:deep:ce:20000 shared:all:all
