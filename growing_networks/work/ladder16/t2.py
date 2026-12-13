import l16
for L, N, lr in ((2, 64, 0.1), (1, 64, 0.1), (1, 96, 0.1)):
    r = l16.fit_sequence(l16.ORDER, N, 0, layers=L, lr=lr)
    print(L, N, lr, r['ok'], '%.2e' % r['work'])
    for s in r['stages'][-5:]:
        print('  ', s['task'], s['steps'], 'new %.2e old %.2e test %.2e' % (s['new'], s['old'], s['test']))
