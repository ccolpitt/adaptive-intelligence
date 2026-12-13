#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=growing_networks/work/chooser
while [ ! -f $P/chain.done ]; do sleep 10; done
taskset -c 3 .venv/bin/python $P/ch_run.py $P/ch004.json 1100,1101,1102,1103,1104,1105,1106,1107,1108,1109 40 fixed,lp,lprel,randu,loss > $P/ch004.log 2>&1
echo done > $P/chain3.done
