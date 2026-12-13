#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
S=1000,1001,1002,1003,1004,1005,1006,1007,1008,1009
P=growing_networks/work/chooser
taskset -c 3 .venv/bin/python $P/ch_run.py $P/ch001.json $S 40 fixed,random,all,lp,loss,rev,randu,lprel > $P/ch001.log 2>&1
taskset -c 3 .venv/bin/python $P/ch_run.py $P/ch002.json $S 12 fixed,random,all,lp,loss,rev "" 12000 > $P/ch002.log 2>&1
taskset -c 3 .venv/bin/python $P/ch_run.py $P/ch003.json $S 4 fixed,random,all,lp,loss,rev grow 60000 > $P/ch003.log 2>&1
echo done > $P/chain.done
