#!/bin/bash
# Start (or restart) the c4-zero training runs that are not alive. Safe at any time;
# each resumes from its last finished cycle.
# Usage: resume.sh [par|head|main|default|all]   default = par and head.
# (main = the one-game-at-a-time baseline; stopped on purpose after 2 cycles, see notes.md)
R=/local/home/cmcol/projects/adaptive-intelligence
WT=$R/.worktrees/c4-zero
WTH=$R/.worktrees/c4-zero-head
M=$R/swarm/agents/c4-zero
PY=$R/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
start() { arm=$1; cores=$2; d=$M/runs/$arm; mkdir -p $d
  if [ -f $d/pid ] && kill -0 "$(cat $d/pid)" 2>/dev/null; then echo "$arm alive (pid $(cat $d/pid), cores $cores)"; return; fi
  case $arm in
    par)  cd $WT;  SCRIPT=experiments/exp_035_parallel_selfplay.py; ARG="" ;;
    head) cd $WTH; SCRIPT=experiments/exp_036_conv_heads.py; ARG="" ;;
    main) cd $WT;  SCRIPT=experiments/exp_034_c4_zero.py; ARG="--arm main" ;;
  esac
  setsid nohup taskset -c $cores $PY -u $SCRIPT run $ARG --root $d/store >> $d/log.txt 2>&1 < /dev/null &
  echo $! > $d/pid; echo "$arm started (pid $!, cores $cores)"; }
which=${1:-default}
[ "$which" = main ] || [ "$which" = all ] && start main 0,1,2
[ "$which" = head ] || [ "$which" = default ] || [ "$which" = all ] && start head 5,6,7
[ "$which" = par ] || [ "$which" = default ] || [ "$which" = all ] && start par 8,9,10
exit 0
