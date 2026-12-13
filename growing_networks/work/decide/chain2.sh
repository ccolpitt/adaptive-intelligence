#!/bin/bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/decide
P=../../../.venv/bin/python; S=200,201,202,203,204,205,206,207,208,209
for fn in "ops 16" "mixed 16"; do taskset -c 0 $P run_main.py $fn $S fresh_w,b main; done
taskset -c 0 $P run_main.py ops 16 200,201,202,203,204 a2,c main
taskset -c 0 $P run_main.py mixed 16 200,201,202,203,204 a2,c main
for fn in "skills 4" "skills 8" "skills 16"; do taskset -c 0 $P run_main.py $fn $S fresh_w,b,a2 main; done
taskset -c 0 $P run_main.py nested 8 $S fresh_w,b,a2,c main
echo done2
