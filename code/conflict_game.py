"""Analytic conflict game for bottleneck passage (Methods, 'Conflict game').

k claimants target one free cell; each pushes with probability s (focal: s').
Outcomes: a lone pusher advances; if nobody pushes one claimant advances with probability 1-h;
with m >= 2 pushers one of them advances with probability (1-mu)^(m-1), otherwise the cell stays empty.

Payoff of a focal claimant: W = (1-a) b P_self + a b P_any - c s'   (a = payoff alignment).
Selection gradient: D(s) = b[(1-a) A(s) + a B(s)] - c, where A = dP_self/ds' and B = dP_any/ds' at s' = s.

Writes, in the folder given as the first argument (default: current folder):
  Fig2c_loss_grid.npy, local_game_checks.csv
"""
import argparse
import os
from fractions import Fraction
from math import comb
import numpy as np
from scipy.stats import binom


def AB(ss, k, mu, h):
    """A(s) = E[dP_self/ds'], B(s) = E[dP_any/ds'] for a focal among k claimants."""
    ss = np.atleast_1d(np.asarray(ss, float))
    M = np.arange(k)
    P = binom.pmf(M[None, :], k - 1, ss[:, None])
    dPf = np.where(M == 0, 1 - (1 - h) / k, (1 - mu) ** M / (M + 1))
    dG = np.where(M == 0, h, -mu * (1 - mu) ** np.maximum(M - 1, 0))
    return P @ dPf, P @ dG


def G(ss, k, mu, h):
    """Probability that the cell is filled when all k claimants push with probability s."""
    ss = np.atleast_1d(np.asarray(ss, float))
    m = np.arange(k + 1)
    P = binom.pmf(m[None, :], k, ss[:, None])
    g = np.where(m == 0, 1 - h, np.where(m == 1, 1.0, (1 - mu) ** np.maximum(m - 1, 0)))
    return P @ g


def strict_crossings(D):
    """Sign changes of D on a grid, ignoring exact zeros (a root on a grid point is counted once)."""
    sg = np.sign(D); sg = sg[sg != 0]
    return int(np.sum(sg[:-1] != sg[1:]))


def ess(k, mu, h, a, drive, ss=np.linspace(0, 1, 4001)):
    """Convergence-stable push probability; drive = b/c. Returns (s*, strict sign changes of D)."""
    A, B = AB(ss, k, mu, h)
    D = drive * ((1 - a) * A + a * B) - 1
    n = strict_crossings(D)
    if D[0] <= 0:
        return 0.0, n
    if D[-1] >= 0:
        return 1.0, n
    i = np.where((D[:-1] > 0) & (D[1:] <= 0))[0][0]
    return ss[i] - D[i] * (ss[i + 1] - ss[i]) / (D[i + 1] - D[i]), n


def a_crit(k, mu):
    """Alignment below which s* = 1 at unbounded drive (closed form, one conflict size)."""
    return (1 - mu) / (1 - mu + k * mu)


def a_crit_mixture(q, mu, h):
    """Threshold for a population that meets conflicts of size k with probability q[k] (size-biased)."""
    num = sum(qk * AB(1.0, k, mu, h)[0][0] for k, qk in q.items())
    den = num - sum(qk * AB(1.0, k, mu, h)[1][0] for k, qk in q.items())
    return num / den, num, num - den


def bernstein_coefficients(k, mu, h, a, cb):
    """Exact (rational) coefficients d_m of D/b in the Bernstein basis of degree k-1."""
    d = [(1 - a) * (1 - (1 - h) / k) + a * h - cb]
    for m in range(1, k):
        d.append((1 - mu) ** (m - 1) * ((1 - a) * (1 - mu) / (m + 1) - a * mu) - cb)
    return d


def sign_changes(seq):
    s = [x for x in seq if x != 0]
    return sum((s[i] > 0) != (s[i + 1] > 0) for i in range(len(s) - 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recompute the local conflict-game calculations.")
    parser.add_argument("out", nargs="?", default=".", help="Directory for the result files.")
    parser.add_argument("--conflicts", default=None, help="Optional replacement for the bundled E1 conflict counts.")
    args = parser.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)
    rows = []
    k, mu, h = 3, 0.5, 0.3
    s = np.linspace(0, 1, 100001); Gs = G(s, k, mu, h)
    s_opt = s[Gs.argmax()]
    A01, B01 = AB(0.1, k, mu, h)
    print(f"k={k} mu={mu} h={h}: argmax G = {s_opt:.4f}, G_max = {Gs.max():.4f}, G(1) = {Gs[-1]:.4f}, "
          f"a_c = {a_crit(k, mu):.4f}, B(0.1) = {B01[0]:+.4f}")
    rows += [("argmax_G_default", s_opt), ("G_max_default", Gs.max()), ("G_at_1_default", Gs[-1]),
              ("a_crit_default", a_crit(k, mu)), ("B_at_0.1_default", B01[0])]

    # 1. Uniqueness: grid check with strict crossings, and exact Bernstein-coefficient check
    sg = np.linspace(0, 1, 4001); multi = tot = 0
    for kk in [2, 3, 4, 5]:
        for mm in [0.1, 0.3, 0.5, 0.7, 0.9]:
            for hh in [0.05, 0.1, 0.3, 0.5]:
                A, B = AB(sg, kk, mm, hh)
                for a in np.linspace(0, 1, 11):
                    for dv in [1.2, 2, 5, 20, 1e6]:
                        tot += 1; multi += strict_crossings(dv * ((1 - a) * A + a * B) - 1) > 1
    exact_bad = exact_tot = 0
    for kk in range(2, 9):
        for mm in [Fraction(i, 20) for i in range(1, 20)]:
            for hh in [Fraction(i, 20) for i in range(0, 21)]:
                for a in [Fraction(i, 10) for i in range(0, 11)]:
                    for cb in [Fraction(1, 10 ** 6), Fraction(1, 100), Fraction(1, 20), Fraction(1, 5), Fraction(1, 2), Fraction(5, 6)]:
                        exact_tot += 1; exact_bad += sign_changes(bernstein_coefficients(kk, mm, hh, a, cb)) > 1
    print(f"grid (4001 points): parameter sets with more than one strict sign change: {multi} of {tot}")
    print(f"exact Bernstein coefficients with more than one sign change: {exact_bad} of {exact_tot}")
    rows += [("grid_multi_crossings", multi), ("grid_sets", tot), ("bernstein_multi", exact_bad), ("bernstein_sets", exact_tot)]

    # 2. a = 1 within symmetric independent strategies: s* maximises net payoff bG - k c s
    dev = 0
    for kk in [2, 3, 4, 5]:
        for mm in [0.1, 0.3, 0.5, 0.7, 0.9]:
            for hh in [0.05, 0.1, 0.3, 0.5]:
                for dv in [5, 100, 1e9]:
                    s1, _ = ess(kk, mm, hh, 1.0, dv)
                    net = G(sg, kk, mm, hh) - kk * sg / dv
                    dev = max(dev, abs(s1 - sg[net.argmax()]))
    print(f"max |s*(a=1) - argmax(G - k s c/b)| = {dev:.4f}")
    rows.append(("max_dev_a1_vs_net_optimum", dev))

    # 3. Role assignment beats every symmetric strategy (b/c = 100, defaults)
    s1, _ = ess(k, mu, h, 1.0, 100)
    G1 = G(s1, k, mu, h)[0]; net1 = G1 - k * s1 / 100
    print(f"a=1, b/c=100: s* = {s1:.4f}, cell filled {G1:.4f}, net {net1:.4f}; designated pusher: filled 1, net {1 - 1 / 100:.4f}")
    rows += [("s_star_a1_bc100", s1), ("G_a1_bc100", G1), ("net_a1_bc100", net1), ("net_role_bc100", 1 - 1 / 100)]

    # 4. Closed-form threshold at unbounded drive (strictly above a_c, s* < 1; below, s* = 1)
    viol = 0
    for kk in [2, 3, 4, 5]:
        for mm in [0.1, 0.3, 0.5, 0.7, 0.9]:
            ac = a_crit(kk, mm)
            for a, want_one in [(max(ac - 0.02, 0), True), (min(ac + 0.02, 1), False)]:
                s1, _ = ess(kk, mm, 0.3, a, 1e9)
                viol += (s1 >= 0.999) != want_one
    print(f"closed-form threshold violations: {viol}")
    rows.append(("threshold_violations", viol))

    # 5. Threshold for the room-wide conflict-size mix at w = 1 and s = 1
    f = args.conflicts or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "E1_conflict_sizes.csv")
    if os.path.exists(f):
        import pandas as pd
        cs = pd.read_csv(f); r1 = cs[(cs.w == 1) & (cs.s == 1.0)].iloc[0]
        n = {kk: r1[f"k{kk}"] for kk in range(2, 10) if r1[f"k{kk}"] > 0}
        tot_part = sum(kk * v for kk, v in n.items())
        q = {kk: kk * v / tot_part for kk, v in n.items()}      # share of contested participations
        ac, num, den = a_crit_mixture(q, mu, h)
        share4 = sum(v for kk, v in q.items() if kk >= 4)
        print(f"mixture threshold (all contested conflicts, w=1, s=1): a_c = {ac:.4f}; share of participations in k>=4: {share4:.3f}")
        rows += [("a_crit_mixture_w1_s1", ac), ("share_participations_k4plus_w1_s1", share4)]

    # 6. Fig. 2c grid: loss of cell-filling probability at unbounded drive over a and mu (k=3, h=0.3)
    aa = np.linspace(0, 1, 101); mus = np.linspace(0.05, 0.95, 91); ssg = np.linspace(0, 1, 2001)
    loss = np.zeros((len(mus), len(aa)))
    for i, m_ in enumerate(mus):
        Gg = G(ssg, 3, m_, 0.3)
        for j, a in enumerate(aa):
            se, _ = ess(3, m_, 0.3, a, 1e9, ss=ssg)
            loss[i, j] = 100 * (1 - np.interp(se, ssg, Gg) / Gg.max())
    np.save(os.path.join(out, "Fig2c_loss_grid.npy"), loss)
    import csv
    with open(os.path.join(out, "local_game_checks.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([("quantity", "value")] + rows)
    print("saved Fig2c_loss_grid.npy and local_game_checks.csv")
