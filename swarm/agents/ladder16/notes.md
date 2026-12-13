start 15:37 UTC; deadline 18:07
15:45 sep sweep running (tuning), chain1 queues shared sweeps main,layer1,every,random. registered l16-001..004. final.py written; final_prod.py + prod sweeps todo.
16:12 sharing the B1-B4 answer group helps (B3 570->100 steps). one-layer N64 lr.1 seed0 ratio ~0.72 vs tuned sep 1.57e9. chain2.sh runs shared sweeps then prod sweeps.
16:50 headline (layer1 N64 lr.1 shared, share B head): ratio .79 med, 8/10 <1. validate.py makes sep robust. chain3 runs random/privhead final, prod validate+final_prod.
