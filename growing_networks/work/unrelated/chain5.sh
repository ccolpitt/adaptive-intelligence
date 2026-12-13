export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=../../../.venv/bin/python
while pgrep -f "run_fam.py c_ops 16" > /dev/null; do sleep 5; done
taskset -c 1 $P run_fam.py d_skills 4
taskset -c 1 $P ur003_mixed.py > ur003.log 2>&1
taskset -c 1 $P ur004_predict.py > ur004.log 2>&1
for a in "d_skills 2" "b_overlap 2" "e_pairs 4" "c_brief 5" "d_skills 8"; do taskset -c 1 $P run_fam.py $a; done
