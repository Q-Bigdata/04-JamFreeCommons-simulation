"""Independent reference implementation of the bottleneck automaton in Python/NumPy.

Written from the model description in Methods, not translated from ca.c, and with its own random-number
generator, so it validates the C implementation statistically (same rules, different random streams).
Slow (pure Python loop over agents); use only for validation.

Usage: python numpy_reference.py            # also uses the C core when its shared library is available
"""
import os, sys, time
import numpy as np

MOORE = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def simulate(s, w=1, Lx=21, Ly=20, N=160, T=6000, burn=500, mu=0.5, h=0.3, eps=0.05, seed=0):
    rng = np.random.default_rng(seed)
    c0 = Lx // 2 - (w - 1) // 2 if w % 2 else Lx // 2 - w // 2
    exits_x = set(range(c0, c0 + w))
    valid = np.zeros((Ly, Lx), bool); valid[1:, :] = True
    for x in exits_x: valid[0, x] = True
    yy, xx = np.mgrid[0:Ly, 0:Lx]
    F = np.min([np.hypot(yy, xx - c) for c in exits_x], axis=0); F[~valid] = np.inf
    occ = -np.ones((Ly, Lx), int)
    floor = [(y, x) for y in range(1, Ly) for x in range(Lx)]
    start = rng.choice(len(floor), N, replace=False)
    pos = [floor[i] for i in start]
    for i, (y, x) in enumerate(pos): occ[y, x] = i
    back = [(y, x) for y in range(Ly - 4, Ly) for x in range(Lx)]
    n_exit = 0
    for t in range(T):
        for i in range(N):                                     # agents in an exit cell leave and re-enter at the back
            y, x = pos[i]
            if y == 0:
                occ[y, x] = -1
                free = [c for c in back if occ[c] < 0]
                pos[i] = free[rng.integers(len(free))]; occ[pos[i]] = i
                if t >= burn: n_exit += 1
        claims = {}
        for i in range(N):                                     # each agent targets a free lower-field neighbour
            y, x = pos[i]; f0 = F[y, x]; cand = []
            for dy, dx in MOORE:
                ny, nx = y + dy, x + dx
                if 0 <= ny < Ly and 0 <= nx < Lx and valid[ny, nx] and occ[ny, nx] < 0 and F[ny, nx] < f0 - 1e-9:
                    cand.append((F[ny, nx], (ny, nx)))
            if not cand: continue
            if rng.random() < eps: tgt = cand[rng.integers(len(cand))][1]
            else:
                best = min(c[0] for c in cand); top = [c[1] for c in cand if abs(c[0] - best) <= 1e-12]
                tgt = top[rng.integers(len(top))]
            claims.setdefault(tgt, []).append(i)
        for cell, cl in claims.items():                        # resolve each contested cell
            k = len(cl); push = rng.random(k) < s; m = int(push.sum())
            p = 1.0 if k == 1 or m == 1 else ((1 - h) if m == 0 else (1 - mu) ** (m - 1))
            if rng.random() >= p: continue
            win = cl[rng.choice(np.flatnonzero(push))] if m >= 1 else cl[rng.integers(k)]
            occ[pos[win]] = -1; pos[win] = cell; occ[cell] = win
    return n_exit / (T - burn)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    rows = []
    for s in (0.0, 0.3, 1.0):
        t0 = time.time(); J = [simulate(s, seed=sd) for sd in range(5)]
        line = f"s = {s}: NumPy reference J = {np.mean(J):.4f} +/- {np.std(J, ddof=1) / np.sqrt(len(J)):.4f}"
        try:
            import ca_lib
            Jc = [ca_lib.run(np.full(160, s), T=6000, burn=500, seed=5000 + sd)["n_exit"].sum() / 5500 for sd in range(5)]
            line += f"; C core J = {np.mean(Jc):.4f} +/- {np.std(Jc, ddof=1) / np.sqrt(len(Jc)):.4f}"
        except OSError:
            pass
        print(line + f"  ({time.time() - t0:.0f} s)", flush=True)
