#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R() { taskset -c 4 .venv/bin/python growing_networks/work/ladder/l6_run.py "$@"; }
R 300,301,302 climb:all:all climb:16:16 climb:8:8 climb:mass:mass climb:32:32 climb:16:all climb:all:16 climb:mass:all climb:all:mass climb:8:all climb:all:8 alone:flat
R 200,201,202,203,204,205,206,207,208,209 climb:all:all alone:flat alone:deep
