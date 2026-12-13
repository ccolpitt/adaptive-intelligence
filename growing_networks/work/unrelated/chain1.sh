export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=../../../.venv/bin/python
for a in "c_ops 16" "b_overlap 16" "b_disjoint 4" "e_pairs 16" "e_same_pair 16" "a_brackets 4" "c_brief 5"; do
  taskset -c 1 $P tune_sep_all.py $a
done
