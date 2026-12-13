p='/local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception/perception/binding.py'
s=open(p).read()
s=s.replace('''        if self.arm == "H":      # relative''','''        if self.arm in ("H", "K"):      # relative''')
s=s.replace('''            g = g / g.max(1, keepdim=True).values
        return g''','''            g = g / g.max(1, keepdim=True).values
            if self.arm == "K":      # hard gate: closed means exactly zero (straight-through gradient)
                g = (g > 0.5).float() + g - g.detach()
        return g''')
for a,b in [('if arm in ("G", "H"):','if arm in ("G", "H", "K"):'),('if a in ("G", "H"):','if a in ("G", "H", "K"):'),('if self.arm in ("G", "H"):','if self.arm in ("G", "H", "K"):'),('if net.arm in ("G", "H"):','if net.arm in ("G", "H", "K"):'),('(1 if arm in ("G", "H") else 0)) + ([gate_lr] if arm in ("G", "H") else [])','(1 if arm in ("G", "H", "K") else 0)) + ([gate_lr] if arm in ("G", "H", "K") else [])')]:
    s=s.replace(a,b)
open(p,'w').write(s)
