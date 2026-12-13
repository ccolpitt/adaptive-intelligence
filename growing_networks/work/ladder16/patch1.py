s = open('l16.py').read()
s = s.replace('def __init__(self, tasks, N, layers=2, pf=0.0, seed=0, direct=True):',
              'def __init__(self, tasks, N, layers=2, pf=0.0, seed=0, direct=True, share_head=True):')
s = s.replace('self.layers = layers; self.direct = direct', 'self.layers = layers; self.direct = direct; self.share_head = share_head')
s = s.replace('''        self.Wo = torch.nn.ParameterDict({"k_"+t: P(r(D[t]["O"], N, sc=0.3)) for t in self.tasks})
        self.Do = torch.nn.ParameterDict({"k_"+t: P(r(D[t]["O"], self.nin, sc=0.1) * D[t]["act"]) for t in self.tasks})
        self.bo = torch.nn.ParameterDict({"k_"+t: P(torch.zeros(D[t]["O"])) for t in self.tasks})''',
'''        # B1..B4 give the same answer (a value in -4..8, 13 nodes); with share_head they use one answer group
        hk = self.hk
        self.Wo = torch.nn.ParameterDict({"k_"+hk(t): P(r(D[t]["O"], N, sc=0.3)) for t in self.tasks})
        self.Do = torch.nn.ParameterDict({"k_"+hk(t): P(r(D[t]["O"], self.nin, sc=0.1) * D[t]["act"]) for t in self.tasks})
        self.bo = torch.nn.ParameterDict({"k_"+hk(t): P(torch.zeros(D[t]["O"])) for t in self.tasks})''')
s = s.replace('    def _layer(self,', '''    def hk(self, t):
        return "Bgroup" if (self.share_head and t in ("B1", "B2", "B3", "B4")) else t

    def _layer(self,''', 1)
s = s.replace('self.Wo["k_"+t]', 'self.Wo["k_"+self.hk(t)]').replace('self.bo["k_"+t]', 'self.bo["k_"+self.hk(t)]').replace('self.Do["k_"+t]', 'self.Do["k_"+self.hk(t)]')
s = s.replace('''        for t in tasks:
            n += D[t]["O"] * (self.N + (D[t]["a"] if self.direct else 0) + 1)
        return n''', '''        seen = set()
        for t in tasks:
            if self.hk(t) in seen: continue
            seen.add(self.hk(t))
            n += D[t]["O"] * (self.N + (D[t]["a"] if self.direct else 0) + 1)
        return n''')
s = s.replace('lessons="lazy", n_old=2, direct=True):', 'lessons="lazy", n_old=2, direct=True, share_head=True):')
s = s.replace('net = Net(order, N, layers, pf, seed, direct); work = 0', 'net = Net(order, N, layers, pf, seed, direct, share_head); work = 0')
open('l16.py', 'w').write(s)
