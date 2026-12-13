import time, l16
for sh in (True, False):
    for N, lr in ((48, 0.03), (64, 0.1)):
        t0 = time.time(); r = l16.fit_sequence(l16.ORDER, N, 0, lr=lr, share_head=sh)
        print(sh, N, lr, r['ok'], '%.2e' % r['work'], [(s['task'], s['steps']) for s in r['stages']][-4:], round(time.time() - t0, 1), flush=True)
