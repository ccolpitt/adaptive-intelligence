cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/scaling
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in 4 8 16; do
taskset -c 1 ../../../.venv/bin/python run_arm2.py c_ops $n base 640 650
for a in h_base h_les_all h_pool128 h_pool256 h_pool256_k4_q25 h_pool128_k4_q25 h_pool512_k4_q25 nh_pool256_k4_q25; do
taskset -c 1 ../../../.venv/bin/python run_arm3.py c_ops $n $a 640 650
done; done
