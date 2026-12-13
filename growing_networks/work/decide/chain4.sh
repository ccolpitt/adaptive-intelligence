#!/bin/bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/decide
P=../../../.venv/bin/python; S=200,201,202,203,204,205,206,207,208,209
taskset -c 0 $P run_main.py nested 8 $S fresh_w,a2,b0 main
for fn in "nested 4" "nested 2" "ops 4" "ops 8" "mixed 4" "mixed 8"; do taskset -c 0 $P run_main.py $fn $S b0 main; done
taskset -c 0 $P run_main.py ops 16 200,201,202,203,204 b0 main
taskset -c 0 $P run_main.py mixed 16 200,201,202,203,204 b0 main
echo done4
