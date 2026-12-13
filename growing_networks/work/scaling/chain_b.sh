cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/scaling
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in 4 8 16; do
for a in base test_every25 test_every50 test_q25 test_k4 test_k4_q25 test_k4_every25 les_none_init les_q25 les_wrong les_n1 les_n4 les_wrong_n1; do
taskset -c 1 ../../../.venv/bin/python run_arm.py c_ops $n $a 610 620
done; done
