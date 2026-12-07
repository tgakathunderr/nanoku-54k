"""Sudoku core: puzzle parsing, exact solver (constraint propagation + DFS),
optional neural guidance, and symmetry augmentation.

Cells are indexed 0..80 row-major. Digits 1..9, 0 = empty.
Candidates are 9-bit masks (bit d-1 set => digit d possible).
"""
import numpy as np
import numba as nb

# ---------------------------------------------------------------- geometry
UNITS = np.zeros((27, 9), np.int64)
for r in range(9):
    UNITS[r] = [r * 9 + c for c in range(9)]
for c in range(9):
    UNITS[9 + c] = [r * 9 + c for r in range(9)]
for b in range(9):
    br, bc = 3 * (b // 3), 3 * (b % 3)
    UNITS[18 + b] = [(br + i) * 9 + bc + j for i in range(3) for j in range(3)]
CELL_UNITS = np.zeros((81, 3), np.int64)
for i in range(81):
    r, c = divmod(i, 9)
    CELL_UNITS[i] = [r, 9 + c, 18 + 3 * (r // 3) + c // 3]
PEERS = np.zeros((81, 20), np.int64)
for i in range(81):
    s = set()
    for u in CELL_UNITS[i]:
        s.update(UNITS[u].tolist())
    s.discard(i)
    PEERS[i] = sorted(s)

POPC = np.array([bin(m).count("1") for m in range(512)], np.int64)
LOWBIT = np.array([(m & -m).bit_length() - 1 if m else -1 for m in range(512)], np.int64)


def parse(line):
    s = line.strip()[:81]
    return np.array([0 if ch in ".0" else int(ch) for ch in s], np.int8)


def load_file(zf, name, limit=None):
    out = []
    with zf.open(name) as f:
        for raw in f:
            t = raw.decode().strip()
            if not t or t.startswith("#") or len(t) < 81:
                continue
            out.append(parse(t))
            if limit and len(out) >= limit:
                break
    return np.stack(out)


# ---------------------------------------------------------------- solver
@nb.njit(cache=True)
def _assign_ok(cand):
    return True


@nb.njit(cache=True)
def propagate(cand, peers, units, popc):
    """Naked + hidden singles until fixpoint. Returns False on contradiction."""
    done = np.zeros(81, np.bool_)
    changed = True
    while changed:
        changed = False
        for i in range(81):
            m = cand[i]
            if m == 0:
                return False
            if popc[m] == 1 and not done[i]:
                done[i] = True
                for k in range(20):
                    p = peers[i, k]
                    if cand[p] & m:
                        cand[p] &= ~m
                        if cand[p] == 0:
                            return False
                        changed = True
        for u in range(27):
            for d in range(9):
                bit = 1 << d
                cnt = 0
                last = -1
                for k in range(9):
                    if cand[units[u, k]] & bit:
                        cnt += 1
                        last = units[u, k]
                if cnt == 0:
                    return False
                if cnt == 1 and cand[last] != bit:
                    cand[last] = bit
                    changed = True
    return True


@nb.njit(cache=True)
def init_cand(grid):
    cand = np.full(81, 511, np.int64)
    for i in range(81):
        if grid[i] > 0:
            cand[i] = 1 << (grid[i] - 1)
    return cand


@nb.njit(cache=True)
def solve(grid, probs, use_probs, peers, units, popc, max_nodes):
    """Exact DFS with propagation and MRV.
    If use_probs, ties in MRV are broken by the network's confidence and
    values are tried in order of network probability.
    Returns (solution[81], n_guesses, n_solutions_found<=2 flag not used)."""
    stack = np.zeros((82, 81), np.int64)
    # per-depth: chosen cell and the remaining value order
    cell_at = np.zeros(82, np.int64)
    order = np.zeros((82, 9), np.int64)
    olen = np.zeros(82, np.int64)
    opos = np.zeros(82, np.int64)
    sol = np.zeros(81, np.int64)
    cand = init_cand(grid)
    nodes = 0
    if not propagate(cand, peers, units, popc):
        return sol, nodes, False
    depth = 0
    stack[0] = cand
    # choose branch for depth 0
    while True:
        cur = stack[depth]
        # find MRV cell
        best = -1
        bestn = 10
        bestc = -1.0
        for i in range(81):
            n = popc[cur[i]]
            if n > 1:
                if n < bestn:
                    bestn = n; best = i
                    if use_probs:
                        mx = 0.0
                        for d in range(9):
                            if (cur[i] >> d) & 1 and probs[i, d] > mx:
                                mx = probs[i, d]
                        bestc = mx
                elif n == bestn and use_probs:
                    mx = 0.0
                    for d in range(9):
                        if (cur[i] >> d) & 1 and probs[i, d] > mx:
                            mx = probs[i, d]
                    if mx > bestc:
                        bestc = mx; best = i
        if best == -1:
            for i in range(81):
                sol[i] = LOWBIT_NB(cur[i]) + 1
            return sol, nodes, True
        # build value order
        k = 0
        for d in range(9):
            if (cur[best] >> d) & 1:
                order[depth, k] = d
                k += 1
        if use_probs:
            for a in range(k):
                for b in range(a + 1, k):
                    if probs[best, order[depth, b]] > probs[best, order[depth, a]]:
                        t = order[depth, a]; order[depth, a] = order[depth, b]; order[depth, b] = t
        olen[depth] = k
        opos[depth] = 0
        cell_at[depth] = best
        # try values, backtracking as needed
        while True:
            if opos[depth] >= olen[depth]:
                depth -= 1
                if depth < 0:
                    return sol, nodes, False
                continue
            d = order[depth, opos[depth]]
            opos[depth] += 1
            nodes += 1
            if nodes > max_nodes:
                return sol, nodes, False
            nxt = stack[depth].copy()
            nxt[cell_at[depth]] = 1 << d
            if propagate(nxt, peers, units, popc):
                stack[depth + 1] = nxt
                depth += 1
                break


@nb.njit(cache=True)
def LOWBIT_NB(m):
    d = 0
    while not (m >> d) & 1:
        d += 1
    return d


def solve_grid(grid, probs=None, max_nodes=10_000_000):
    use = probs is not None
    p = probs.astype(np.float64) if use else np.zeros((81, 9))
    sol, nodes, ok = solve(grid.astype(np.int64), p, use, PEERS, UNITS, POPC, max_nodes)
    return sol.astype(np.int8), int(nodes), bool(ok)


def propagated_candidates(grid):
    """9-bit candidate masks after constraint propagation (for model input)."""
    cand = init_cand(grid.astype(np.int64))
    propagate(cand, PEERS, UNITS, POPC)
    return cand


def cand_bits(cands):
    """(N,81) masks -> (N,81,9) float32 0/1."""
    return ((cands[..., None] >> np.arange(9)) & 1).astype(np.float32)


def is_valid_solution(sol, puzzle):
    g = sol.reshape(9, 9)
    if (puzzle > 0).any() and (sol[puzzle > 0] != puzzle[puzzle > 0]).any():
        return False
    for u in UNITS:
        if sorted(sol[u].tolist()) != list(range(1, 10)):
            return False
    return True


# ---------------------------------------------------------------- augmentation
def random_symmetry(rng):
    """A random validity-preserving Sudoku transform (cell permutation + digit relabel)."""
    bands = rng.permutation(3)
    rows = np.concatenate([b * 3 + rng.permutation(3) for b in bands])
    stacks = rng.permutation(3)
    cols = np.concatenate([s * 3 + rng.permutation(3) for s in stacks])
    perm = (rows[:, None] * 9 + cols[None, :])
    if rng.random() < 0.5:
        perm = perm.T
    digits = np.concatenate([[0], rng.permutation(9) + 1])
    return perm.reshape(-1), digits


def augment(puzzles, solutions, rng):
    P = np.empty_like(puzzles); S = np.empty_like(solutions)
    for i in range(len(puzzles)):
        perm, dg = random_symmetry(rng)
        P[i] = dg[puzzles[i][perm]]
        S[i] = dg[solutions[i][perm]]
    return P, S
