from gr022_cheap_sharing import *
for arm in ARMS:
    print(arm,[ (lambda r:(r['hidden'],r['all_kept'],r['work'],r['rethinks'],r['wins']))(run(arm,s)) for s in (4000,4001,4002)],flush=True)
