cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/scaling
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f "sh chain_c.sh" > /dev/null; do sleep 10; done
for n in 4 8 16; do
for a in base les_n4 les_n8 les_all les_all_lazy pool64 pool128 pool256 pool128_k4 pool128_k4_q25 les_n4_k4 les_n8_k4 les_all_k4; do
taskset -c 1 ../../../.venv/bin/python run_arm2.py c_ops $n $a 630 640
done; done
