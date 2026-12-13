cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/scaling
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in 2 4 8 16; do taskset -c 1 ../../../.venv/bin/python run_arm.py c_ops $n base 600 610; done
