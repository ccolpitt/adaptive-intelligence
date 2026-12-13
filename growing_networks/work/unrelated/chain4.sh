export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=../../../.venv/bin/python
while pgrep -f "run_fam.py d_skills 4" > /dev/null; do sleep 5; done
for a in "c_ops 2" "c_ops 8" "a_brackets 2" "e_same_pair 2" "e_same_pair 8"; do taskset -c 1 $P run_fam.py $a; done
taskset -c 1 $P ur005_firing.py > ur005.log 2>&1
taskset -c 1 $P ur003_mixed.py > ur003.log 2>&1
taskset -c 1 $P run_fam.py c_ops 16
taskset -c 1 $P ur004_predict.py > ur004.log 2>&1
for a in "d_skills 2" "b_overlap 2" "e_pairs 4" "e_pairs 2" "d_skills 8" "e_pairs 8" "c_brief 5"; do taskset -c 1 $P run_fam.py $a; done
