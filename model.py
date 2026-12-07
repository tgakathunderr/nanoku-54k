"""Unit-pooled Recurrent Relational Network for Sudoku.

Each of the 81 cells keeps a hidden state. At every step a cell receives one
message per unit it belongs to (row, column, box). The message is computed
from its own state and the pooled states of the other 8 cells in that unit:
an O(243)-per-puzzle simplification of the Recurrent Relational Network
(Palm et al., NeurIPS 2018), which sends 1620 pairwise messages.
States are updated by a GRU; every step predicts all 81 digits, and the loss
is averaged over steps so the network learns a convergent procedure.
"""
import torch
import torch.nn as nn
import numpy as np
from sudoku_core import UNITS, CELL_UNITS

IN_FEATS = 10 + 9 + 18  # given digit one-hot(0..9) + candidate bits + row/col one-hot


class SudokuRRN(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        H = hidden
        self.H = H
        self.inp = nn.Sequential(nn.Linear(IN_FEATS, H), nn.ReLU(), nn.Linear(H, H))
        self.phi = nn.Sequential(nn.Linear(H, H), nn.ReLU())
        self.psi = nn.Sequential(nn.Linear(2 * H, H), nn.ReLU(), nn.Linear(H, H))
        self.upd = nn.Sequential(nn.Linear(2 * H, H), nn.ReLU())
        self.gru = nn.GRUCell(H, H)
        self.out = nn.Linear(H, 9)
        self.register_buffer("units", torch.as_tensor(UNITS))          # 27x9
        self.register_buffer("cell_units", torch.as_tensor(CELL_UNITS))  # 81x3
        rc = np.zeros((81, 18), np.float32)
        for i in range(81):
            rc[i, i // 9] = 1; rc[i, 9 + i % 9] = 1
        self.register_buffer("rc", torch.as_tensor(rc))

    def features(self, puzzles, cands):
        """puzzles (B,81) long, cands (B,81,9) float."""
        B = puzzles.shape[0]
        oh = torch.nn.functional.one_hot(puzzles, 10).float()
        return torch.cat([oh, cands, self.rc.expand(B, 81, 18)], -1)

    def forward(self, puzzles, cands, steps=24):
        B = puzzles.shape[0]
        H = self.H
        x = self.inp(self.features(puzzles, cands))      # B,81,H
        h = torch.zeros(B * 81, H, device=x.device)
        hv = x
        logits = []
        mask = (cands - 1.0) * 1e4  # digits ruled out by propagation can never be predicted
        for _ in range(steps):
            f = self.phi(hv)                               # B,81,H
            pooled = f[:, self.units].sum(2)               # B,27,H
            # for each cell and each of its 3 units: pooled minus self
            others = pooled[:, self.cell_units] - f[:, :, None, :]   # B,81,3,H
            hs = hv[:, :, None, :].expand(-1, -1, 3, -1)
            msg = self.psi(torch.cat([hs, others], -1)).sum(2)       # B,81,H
            u = self.upd(torch.cat([x, msg], -1))
            h = self.gru(u.reshape(-1, H), h)
            hv = h.view(B, 81, H)
            logits.append(self.out(hv) + mask)
        return logits  # list of (B,81,9)


class CandidateRRN(nn.Module):
    """Recurrent relational network over the 729 (cell, digit) candidates.

    Node (i, d) means "cell i holds digit d". Each step it pools messages from
      * the other 8 digits of the same cell, and
      * the same digit in the other 8 cells of its row, column and box —
    exactly the four constraint groups of Sudoku's exact-cover form, so rules
    like naked and hidden singles are a single pooling step, and chains of
    deductions are repeated steps. A GRU updates each node; each step outputs
    a logit per candidate, normalised over the 9 digits of every cell.
    """

    def __init__(self, hidden=48):
        super().__init__()
        H = self.H = hidden
        self.inp = nn.Sequential(nn.Linear(4, H), nn.ReLU(), nn.Linear(H, H))
        self.phi = nn.Sequential(nn.Linear(H, H), nn.ReLU())
        self.msg = nn.Sequential(nn.Linear(5 * H, 2 * H), nn.ReLU(), nn.Linear(2 * H, H))
        self.norm = nn.LayerNorm(H)
        self.gru = nn.GRUCell(2 * H, H)
        self.out = nn.Linear(H, 1)
        self.register_buffer("units", torch.as_tensor(UNITS))
        self.register_buffer("cell_units", torch.as_tensor(CELL_UNITS))

    def forward(self, puzzles, cands, steps=24):
        B = puzzles.shape[0]; H = self.H
        given = torch.nn.functional.one_hot(puzzles, 10)[..., 1:].float()       # B,81,9
        isgiven = (puzzles > 0).float()[..., None].expand(-1, -1, 9)
        nc = cands.sum(-1, keepdim=True).expand(-1, -1, 9) / 9.0
        feat = torch.stack([cands, given, isgiven, nc], -1)                     # B,81,9,4
        x = self.inp(feat)
        h = torch.zeros(B * 729, H, device=x.device)
        hv = x
        mask = (cands - 1.0) * 1e4
        logits = []
        for _ in range(steps):
            f = self.phi(hv)                                     # B,81,9,H
            cell = f.sum(2, keepdim=True) - f                    # other digits in same cell
            pooled = f[:, self.units].sum(2)                     # B,27,9,H
            uni = pooled[:, self.cell_units] - f[:, :, None]     # B,81,3,9,H
            z = torch.cat([hv, cell, uni[:, :, 0], uni[:, :, 1], uni[:, :, 2]], -1)
            m = self.msg(z)
            u = torch.cat([x, self.norm(m)], -1)
            h = self.gru(u.reshape(-1, 2 * H), h)
            hv = h.view(B, 81, 9, H)
            logits.append(self.out(hv).squeeze(-1) + mask)
        return logits
