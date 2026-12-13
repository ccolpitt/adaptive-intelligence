#!/bin/bash
# Round six queue: 6 worker loops, one per core, pull jobs in priority order (atomic claim by mkdir).
# Resumable: rerun this script; finished runs are skipped, unfinished ones resume from their state.
R=/local/home/cmcol/projects/adaptive-intelligence
W=$R/.worktrees/games
PY=$R/.venv/bin/python
O=$R/swarm/agents/games/runs/r6
LOCKS=$O/_claims
mkdir -p $O $LOCKS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
G=${G:-3000}
JOBS=(
"base_s1 1"
"base_s2 2"
"s42_s1 1 --sampling-moves 42"
"s4_s1 1 --sampling-moves 4"
"conv5_s1 1 --conv-layers 5"
"conv2_s1 1 --conv-layers 2"
"c32_s1 1 --channels 32"
"c16_s1 1 --channels 16"
"lr3e-4_s1 1 --lr 0.0003"
"lr3e-3_s1 1 --lr 0.003"
"base_s3 3"
"base_s4 4"
)
worker() {
  core=$1
  cd $W
  for j in "${JOBS[@]}"; do
    set -- $j
    name=$1; seed=$2; shift 2
    if grep -q finished $O/$name.out 2>/dev/null; then continue; fi
    mkdir $LOCKS/$name 2>/dev/null || continue
    taskset -c $core $PY experiments/c4_curves.py --name $name --seed $seed --games $G --out $O "$@" >> $O/$name.out 2>&1
  done
}
rm -rf $LOCKS; mkdir -p $LOCKS
for c in 5 6 7 13 14 15; do worker $c & sleep 1; done
wait
