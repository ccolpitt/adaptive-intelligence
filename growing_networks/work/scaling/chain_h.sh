cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/scaling
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f "sh chain_g.sh" > /dev/null; do sleep 5; done
for n in 4 8 16; do
taskset -c 1 ../../../.venv/bin/python run_arm2.py c_ops $n base 660 670
for a in h_pool256_k4_q25 g8_pool256_k4_q25 g8_h_base; do
taskset -c 1 ../../../.venv/bin/python run_arm3.py c_ops $n $a 660 670
done; done
