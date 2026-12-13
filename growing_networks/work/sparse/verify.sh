#!/bin/zsh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence
D=growing_networks/work/sparse
taskset -c 1 .venv/bin/python $D/sp002_watching.py --seeds 6300,6301,6302 > $D/verify_sp002.log 2>&1
taskset -c 1 .venv/bin/python $D/sp003_sequence.py --seeds 6300,6301,6302 > $D/verify_sp003.log 2>&1
taskset -c 1 .venv/bin/python $D/sp001_arms.py --seeds 6300,6301 > $D/verify_sp001.log 2>&1
echo finished >> $D/verify_sp001.log
