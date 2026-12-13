#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=../../swarm/agents/perception/out7
P=../../.venv/bin/python
while pgrep -f "exp_096_ordered|exp_097_shape|run097.sh" >/dev/null; do sleep 15; done
taskset -c 11 $P experiments/exp_098_two_objects.py run --out $O/a098 --seeds 9801,9803 > $O/a098.log 2>&1 &
taskset -c 12 $P experiments/exp_098_two_objects.py run --out $O/b098 --seeds 9802,9804 > $O/b098.log 2>&1 &
wait
taskset -c 11 $P experiments/exp_099_fewer_pictures.py run --out $O/a099 --seeds 9901,9903 > $O/a099.log 2>&1 &
taskset -c 12 $P experiments/exp_099_fewer_pictures.py run --out $O/b099 --seeds 9902,9904 > $O/b099.log 2>&1 &
wait
if [ -f experiments/exp_100_shared_meaning_ordered.py ]; then
taskset -c 11 $P experiments/exp_100_shared_meaning_ordered.py run --out $O/a100 --seeds 10001,10003 > $O/a100.log 2>&1 &
taskset -c 12 $P experiments/exp_100_shared_meaning_ordered.py run --out $O/b100 --seeds 10002,10004 > $O/b100.log 2>&1 &
wait
fi
