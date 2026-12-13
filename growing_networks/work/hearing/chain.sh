#!/bin/zsh
# runs h002..h006 one after another on core 5, after h001 has finished
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/hearing
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f h001_rungs.py > /dev/null; do sleep 5; done
for h in h002_count_beeps h003_fast_slow h005_tunes h006_ladder_helps h004_join; do
  taskset -c 5 ../../../.venv/bin/python $h.py > out/$h.log 2>&1
done
