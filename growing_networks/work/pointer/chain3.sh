#!/bin/zsh
# After the 13 Dec restart: finish p006 (resumes), run p007, then p005.
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/pointer
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for p in p006_held_back p007_mixed_control p005_calc; do
  taskset -c 4 ../../../.venv/bin/python $p.py >> ${p%%_*}_after.log 2>&1
done
echo done > chain3.done
