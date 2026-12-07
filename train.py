"""Reproduce training of the candidate-level Sudoku network.

Usage:  python train.py path/to/tdoku/data.zip
Data:   tdoku benchmark collections (https://github.com/t-dillon/tdoku, data.zip).
Writes: nanoku-54k.pt
The reported model: 120 steps (batch 48, lr 2e-3) then 900 steps (batch 32,
cosine schedule from 2e-3), ~32 min on 2 CPU cores. More steps keep helping.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import math, zipfile, numpy as np, torch
import sudoku_core as sc
from model import CandidateRRN

z = zipfile.ZipFile(sys.argv[1])
p17 = sc.load_file(z, "data/puzzles2_17_clue")
unb = sc.load_file(z, "data/puzzles1_unbiased", limit=300000)
rng = np.random.default_rng(0)
idx = rng.permutation(len(p17))
p17_train = p17[idx[2000:]]                       # first 2000 (this permutation) held out for testing
X = np.concatenate([unb, p17_train])
res = [sc.solve_grid(g) for g in X]
sols = np.stack([r[0] for r in res]); guesses = np.array([r[1] for r in res])
hard = guesses > 0                                 # keep puzzles propagation alone can't finish
Xtr, Ytr = X[hard], sols[hard]
print("training puzzles:", len(Xtr))

torch.set_num_threads(2); torch.manual_seed(0)
net = CandidateRRN(48)
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
rng = np.random.default_rng(1)


def make_batch(B, reveal_max=40):
    ii = rng.integers(0, len(Xtr), B)
    P, S = sc.augment(Xtr[ii], Ytr[ii], rng)     # random Sudoku symmetry per puzzle
    for b in range(B):                            # curriculum: reveal 0..reveal_max solution digits
        k = rng.integers(0, reveal_max + 1)
        if k:
            emp = np.flatnonzero(P[b] == 0)
            pick = rng.choice(emp, min(k, len(emp) - 1), replace=False)
            P[b, pick] = S[b, pick]
    return P, S


def step(B):
    P, S = make_batch(B)
    C = np.stack([sc.propagated_candidates(g) for g in P])
    pt = torch.as_tensor(P.astype(np.int64)); ct = torch.as_tensor(sc.cand_bits(C))
    yt = torch.as_tensor(S.astype(np.int64) - 1)
    m = ct.sum(-1) > 1                           # only cells propagation left open
    if m.sum() == 0:
        return None
    logs = net(pt, ct, 16)
    loss = sum(torch.nn.functional.cross_entropy(l[m], yt[m]) for l in logs) / len(logs)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return loss.item()


for s in range(120):
    step(48)
TOTAL, WARM = 900, 20
for s in range(1, TOTAL + 1):
    lr = 2e-3 * min(1, s / WARM) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / TOTAL)))
    for g in opt.param_groups:
        g["lr"] = lr
    l = step(32)
    if s % 100 == 0:
        print(s, l); torch.save(net.state_dict(), "nanoku-54k.pt")
torch.save(net.state_dict(), "nanoku-54k.pt")
