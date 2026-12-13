#!/bin/bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/decide
P=../../../.venv/bin/python; S=200,201,202,203,204,205,206,207,208,209; S5=200,201,202,203,204
for fn in "ops 4" "nested 4" "mixed 4" "ops 8" "mixed 8" "ops 2" "nested 2"; do taskset -c 0 $P run_main.py $fn $S bcap main; done
for fn in "ops 16" "mixed 16"; do taskset -c 0 $P run_main.py $fn $S bcap main; done
for fn in "skills 4" "skills 8"; do taskset -c 0 $P run_main.py $fn $S fresh_w,b,bcap,a2 main; done
taskset -c 0 $P run_main.py skills 16 $S5 fresh_w,b,bcap main
taskset -c 0 $P run_main.py nested 8 $S5 fresh_w,b,bcap,a2 main
for fn in "ops 16" "mixed 16"; do taskset -c 0 $P run_main.py $fn $S5 a2,c main; done
echo done3
