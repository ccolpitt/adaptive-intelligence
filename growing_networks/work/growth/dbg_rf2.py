from share import *
for b in (300,3000):
    r,net=run_rethink_first(0,budget=b)
    print(b,r['hidden'],r['extra'],r['wins'],r['mastered_each'],flush=True)
