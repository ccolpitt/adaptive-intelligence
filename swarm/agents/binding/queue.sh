#!/bin/sh
# usage: queue.sh CORE   (CORE 6 or 7). Waits for exp-113 on that core, then runs the rest of the registered experiments.
CORE=$1
R=/local/home/cmcol/projects/adaptive-intelligence
O=$R/swarm/agents/binding/out
P=$R/.venv/bin/python
cd $R/.worktrees/perception
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f "taskset -c $CORE .*exp_11[23]" > /dev/null; do sleep 10; done
T="taskset -c $CORE $P experiments"
if [ "$CORE" = "6" ]; then
  $T/exp_117_hard_gates.py run --out $O/e117a --seeds 11701,11703
  $T/exp_118_two_objects_pixel_colour.py run --out $O/e118a --seeds 11801,11803
  $T/exp_114_pairs_needed.py run --out $O/e114a --seeds 11401 --sets 4,6
  $T/exp_114_pairs_needed.py run --out $O/e114c --seeds 11403 --sets 4
  $T/exp_116_third_property.py run --out $O/e116a --seeds 11601,11603
  $T/exp_115_join_to_number.py run --out $O/e115a --seeds 11501,11503
else
  $T/exp_117_hard_gates.py run --out $O/e117b --seeds 11702,11704
  $T/exp_118_two_objects_pixel_colour.py run --out $O/e118b --seeds 11802,11804
  $T/exp_114_pairs_needed.py run --out $O/e114b --seeds 11402 --sets 4,6
  $T/exp_114_pairs_needed.py run --out $O/e114d --seeds 11403 --sets 6
  $T/exp_116_third_property.py run --out $O/e116b --seeds 11602
  $T/exp_115_join_to_number.py run --out $O/e115b --seeds 11502,11504
fi
echo QUEUE-DONE $CORE
