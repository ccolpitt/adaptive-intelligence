for cfg in "48 0 0.01" "32 0 0.01" "128 0.02 0.01" "128 0.05 0.01" "128 0 0.03" "128 0.05 0.03" "256 0.05 0.03"; do
 echo "== $cfg"; taskset -c 3 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../../../.venv/bin/python pilot1.py $cfg 0 6000 2>&1 | tail -2 | cut -c1-400
done
