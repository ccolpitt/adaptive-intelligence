#!/bin/bash
W=/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/linelength
LOG=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/linelength/runs/logs
mkdir -p $LOG
P=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $W
for EX in ${EXPS:-exp130 exp131 exp132 exp133}; do
  for ph in 1 2 3; do
    taskset -c 5 $P run_jobs.py $ph 0 2 $EX >> $LOG/w0.log 2>&1 &
    taskset -c 6 $P run_jobs.py $ph 1 2 $EX >> $LOG/w1.log 2>&1 &
    wait
    echo "$EX phase $ph done $(date)" >> $LOG/phases.log
  done
done
