export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=../../../.venv/bin/python
while pgrep -f "tune_sep_all.py" > /dev/null; do sleep 10; done
for a in "a_brackets 4" "c_ops 4" "b_overlap 4" "b_disjoint 4" "e_same_pair 4" "e_pairs 4" "d_skills 4" "c_ops 2" "b_overlap 2" "e_pairs 2" "e_same_pair 2" "c_ops 8" "b_overlap 8" "e_pairs 8" "e_same_pair 8" "d_skills 8" "c_ops 16" "b_overlap 16" "e_pairs 16" "e_same_pair 16" "c_brief 5"; do
  taskset -c 1 $P run_fam.py $a
done
