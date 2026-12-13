p='/local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception/perception/binding.py'
s=open(p).read()
s=s.replace('''    def gates(self):
        return torch.sigmoid(self.gate)''','''    def gates(self):
        g = torch.sigmoid(self.gate)
        if self.arm == "H":      # relative gates: the most open gate of an output is 1, so shrinking all gates together is not free
            g = g / g.max(1, keepdim=True).values
        return g''')
s=s.replace('''        if arm == "G":
            self.gate = nn.Parameter''','''        if arm in ("G", "H"):
            self.gate = nn.Parameter''')
s=s.replace('        if a == "G":\n            z = norm3','        if a in ("G", "H"):\n            z = norm3')
s=s.replace('            if self.arm == "G":\n                key = p','            if self.arm in ("G", "H"):\n                key = p')
s=s.replace('        if self.arm == "G":\n            L = L + self.gate_cost','        if self.arm in ("G", "H"):\n            L = L + self.gate_cost')
s=s.replace('    if arm == "G":\n        groups.append','    if arm in ("G", "H"):\n        groups.append')
s=s.replace('(1 if arm == "G" else 0)) + ([gate_lr] if arm == "G" else [])','(1 if arm in ("G", "H") else 0)) + ([gate_lr] if arm in ("G", "H") else [])')
s=s.replace('    if net.arm == "G":\n        out["gates"]','    if net.arm in ("G", "H"):\n        out["gates"]')
open(p,'w').write(s)
