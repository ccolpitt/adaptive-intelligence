export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=../../../.venv/bin/python
while pgrep -f "run_fam.py b_disjoint" > /dev/null; do sleep 5; done
for a in "e_same_pair 4" "d_skills 4" "c_ops 2" "c_ops 8" "a_brackets 2" "e_same_pair 2" "e_same_pair 8" "c_ops 16" "d_skills 2" "b_overlap 2" "e_pairs 4" "e_pairs 2" "d_skills 8" "e_pairs 8" "c_brief 5" "e_same_pair 16"; do
  taskset -c 1 $P run_fam.py $a
done
