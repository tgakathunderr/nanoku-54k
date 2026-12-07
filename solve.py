"""Solve a Sudoku with the trained network + guided exact search.

Usage: python solve.py "4...3.......6..8..........1....5..9..8....6...7.2........1.27..5.3....4.9........"
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import sudoku_core as sc
from model import CandidateRRN

net = CandidateRRN(48)
net.load_state_dict(torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nanoku-54k.pt"), map_location="cpu"))
net.eval()

g = sc.parse(sys.argv[1])
cand = sc.propagated_candidates(g)
with torch.no_grad():
    logits = net(torch.as_tensor(g.astype(np.int64))[None],
                 torch.as_tensor(sc.cand_bits(cand[None])), steps=64)
probs = torch.softmax(logits[-1], -1)[0].numpy()

guess = probs.argmax(-1) + 1
guess[g > 0] = g[g > 0]
sol, n_ai, ok = sc.solve_grid(g, probs)
_, n_classic, _ = sc.solve_grid(g)
print("network alone:", "correct" if (guess == sol).all() else f"{(guess == sol).sum()}/81 cells right")
print(f"guided search guesses: {n_ai}   classic search guesses: {n_classic}")
for r in range(9):
    print(" ".join(str(v) for v in sol[r * 9:(r + 1) * 9]))
