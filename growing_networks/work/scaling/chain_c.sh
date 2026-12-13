cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/scaling
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in 4 8 16; do
for a in base relu N_x2 N_x3 anchor1 anchor10 anchor100 lrk10 lrk100 lrk1000 relu_les_wrong lrk100_les_wrong; do
taskset -c 1 ../../../.venv/bin/python run_arm.py c_ops $n $a 620 630
done; done
