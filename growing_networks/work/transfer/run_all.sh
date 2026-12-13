#!/bin/bash
# phases run one after another; each phase has six workers, one per logical core
W=/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/transfer
LOG=/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/transfer/runs/logs
mkdir -p $LOG
P=/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $W
CORES=(5 6 7 13 14 15)
for ph in ${PHASES:-1 2 3 4}; do
  for w in 0 1 2 3 4 5; do
    taskset -c ${CORES[$w]} $P run_jobs.py $ph $w 6 >> $LOG/ph${ph}_w$w.log 2>&1 &
  done
  wait
  echo "phase $ph done $(date)" >> $LOG/phases.log
done
