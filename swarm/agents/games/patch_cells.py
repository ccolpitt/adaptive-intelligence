"""One-off patch: PolicyValueNet.forward gets cells=True (one move preference per cell, for tic-tac-toe)."""
p = '/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/harness/agents/policy_value.py'
s = open(p).read()
old = '''    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.head_kind == "fcn":
            t = self.trunk(x)'''
new = '''    def forward(self, x: torch.Tensor, cells: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.head_kind == "fcn":
            t = self.trunk(x)
            if cells:   # a piece may go in any empty cell (tic-tac-toe): one preference per cell
                mc = self.move_cells(t).flatten(1)
                v = self.value_cells(t)
                pooled = torch.cat([v.mean(dim=(2, 3)), v.amax(dim=(2, 3))], dim=1)
                value = torch.tanh(self.value_out(F.relu(self.value_fc(pooled)))).squeeze(-1)
                return mc, value'''
assert old in s
open(p, 'w').write(s.replace(old, new, 1))
print("patched")
