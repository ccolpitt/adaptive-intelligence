#!/bin/bash
# Round seven step 4: when a core's 3,000-game run is finished, extend a run on that core to 6,000 games (hard stop 17:55 UTC).
R=/local/home/cmcol/projects/adaptive-intelligence
W=$R/.worktrees/games
PY=$R/.venv/bin/python
O6=$R/swarm/agents/games/runs/r6
O7=$R/swarm/agents/games/runs/r7
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
STOP=$(date -d "2026-12-13 17:55" +%s)
ext() { core=$1; waitfor=$2; dir=$3; name=$4; seed=$5; shift 5
  cd $W
  until grep -q finished $O7/$waitfor.out 2>/dev/null; do sleep 30; done
  left=$(( STOP - $(date +%s) ))
  [ $left -gt 300 ] && timeout $left taskset -c $core $PY experiments/c4_curves.py --name $name --seed $seed --games 6000 --out $dir "$@" >> $dir/$name.ext.out 2>&1; }
ext 5 s4_s2 $O6 base_s1 1 &
ext 6 s4_s3 $O6 base_s2 2 &
ext 7 s4_s4 $O6 base_s3 3 &
ext 13 s42_s2 $O6 base_s4 4 &
ext 14 s42_s3 $O6 s4_s1 1 --sampling-moves 4 &
ext 15 s42_s4 $O7 s4_s2 2 --sampling-moves 4 &
wait
