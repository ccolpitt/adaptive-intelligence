"""The attention-style group for the pointer task (round six, `pointer`). Private code.

Input layout is the pointer_task(..., code=True) layout: k items of V one-hot inputs, then the T-bit code of the pointer.
One small circuit is applied at every position j (the same weights at every position, which is the "module" idea):
  query   q = Wq . p                       (d numbers from the pointer code p)
  key_j   = Wk . tag_j                     (d numbers from the fixed T-bit code tag_j of position j)
  score_j = q . key_j                      (a true product of two activities, summed over d)
  share_j = softmax over j of score_j      ('softmax')  -- the NEW BUILDING BLOCK: an activation function over a GROUP of
            neurons: s_j = exp(z_j) / sum_l exp(z_l). The outputs are positive and add up to one.
            ('sigmoid'): share_j = 1/(1+exp(-score_j)), each alone, not adding up to one. ('raw'): share_j = score_j.
  content = sum_j share_j * item_j         (each item's content passed along in proportion to its share; V numbers)
  logit_v = gamma * content_v + delta_v.
The number of stored numbers is 2*d*T + 1 + V and does not depend on k. Compute per question (connections, same
counting as the other nets, softmax counted as k units): d*T + k*(d*T + d + V) + 2V.
"""
import torch
from pnet import pos_codes


class Attn(torch.nn.Module):
    def __init__(self, k, V, T=3, d=2, mode="softmax", seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.k, self.V, self.T, self.d, self.mode = k, V, T, d, mode
        self.Wq = torch.nn.Parameter(torch.randn(d, T, generator=gen) * 0.5)
        self.Wk = torch.nn.Parameter(torch.randn(d, T, generator=gen) * 0.5)
        self.gamma = torch.nn.Parameter(torch.tensor(2.0))
        self.delta = torch.nn.Parameter(torch.zeros(V))
        self.register_buffer("tags", torch.tensor(pos_codes(k, T)))

    def shares(self, x):
        p = x[:, self.k * self.V:]
        s = (p @ self.Wq.T) @ (self.tags @ self.Wk.T).T          # (B, k)
        if self.mode == "softmax": return torch.softmax(s, 1)
        if self.mode == "sigmoid": return torch.sigmoid(s)
        return s

    def forward(self, x):
        items = x[:, :self.k * self.V].reshape(len(x), self.k, self.V)
        content = (self.shares(x).unsqueeze(2) * items).sum(1)
        return self.gamma * content + self.delta

    def connections(self):
        d, T, k, V = self.d, self.T, self.k, self.V
        return d * T + k * (d * T + d + V) + 2 * V

    def n_params(self):
        return 2 * self.d * self.T + 1 + self.V
