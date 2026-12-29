"""Trajectory-level selection gradients and singular strategies in the bottleneck automaton.

Fitness of a focal agent over a long run (per step):
    W_i = b x_i - c p_i + a * sum_{j != i} (b x_j - c p_j)
x = exits, p = pushes in contested cells, a = payoff alignment (weight on others' net payoffs).
Selection gradient at a monomorphic resident strategy s (per unit b, scaled by population size N):
    N dW/ds_i / b = (1 - a) N dx_i/ds_i + a J'(s) - (c/b) [ (1 - a) N dp_i/ds_i + a P'(s) ]
dx_i/ds_i, dp_i/ds_i: direct effects, from rare mutants at s - d and s + d in resident runs (S2_triads).
J'(s), P'(s): slopes of total exits and contested pushes per step in monomorphic runs (S1). For an
exchangeable population the total effect of one agent's strategy on group output is J'(s)/N.

Usage: python spatial_analysis.py DATA_DIR OUT_DIR   (DATA_DIR holds the CSVs of spatial_invasion.py)
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import binom

FINE = np.linspace(0, 1, 401)
DRIVES = np.logspace(0, 5, 41)          # b/c: value of an exit relative to the cost of a contested push
ALIGN = [0.0, 0.25, 0.5, 0.75, 1.0]


def resample_within(d, key, rng):
    """Bootstrap: resample rows with replacement within each value of `key`."""
    idx = [rng.choice(g, size=len(g), replace=True) for g in d.groupby(key).indices.values()]
    return d.iloc[np.concatenate(idx)]


def loclin(x, y, xe, bw=0.12, deg=2):
    """Local polynomial regression (Gaussian kernel); returns fitted values and first derivatives at xe."""
    x = np.asarray(x, float); y = np.asarray(y, float); f = np.empty(len(xe)); d = np.empty(len(xe))
    for i, x0 in enumerate(xe):
        w = np.exp(-0.5 * ((x - x0) / bw) ** 2); X = np.vander(x - x0, deg + 1, increasing=True)
        WX = X * w[:, None]; beta = np.linalg.lstsq(WX.T @ X, WX.T @ y, rcond=None)[0]
        f[i], d[i] = beta[0], beta[1]
    return f, d


def mono_curves(S1, w, N, rng=None):
    d = S1[(S1.w == w) & (S1.N == N)].copy()
    if rng is not None:   # bootstrap: resample runs within each s
        d = resample_within(d, "s", rng)
    J = d.exits / d.steps; P = d.pushes / d.steps
    Jf, Jd = loclin(d.s, J, FINE); Pf, Pd = loclin(d.s, P, FINE)
    return dict(J=Jf, dJ=Jd, P=Pf, dP=Pd)


def direct_slopes(S2, w, N, mode="both", rng=None, raw=None):
    if raw is not None:
        return smooth_slopes(raw, rng)
    d = S2[(S2.w == w) & (S2.N == N) & (S2["mode"] == mode)]
    rows = []
    for (s, sd), g in d.groupby(["s", "seed"]):
        t = g.set_index("type"); x = t.exits / (t.n * t.steps); p = t.pushes / (t.n * t.steps)
        st = t.s_type
        hi = "plus" if "plus" in t.index else "res"; lo = "minus" if "minus" in t.index else "res"
        ds = st[hi] - st[lo]
        rows.append(dict(s=s, seed=sd, Ndx=t.n.sum() * (x[hi] - x[lo]) / ds, Ndp=t.n.sum() * (p[hi] - p[lo]) / ds,
                         x_res=x["res"], N=t.n.sum()))
    return smooth_slopes(pd.DataFrame(rows), rng)


def smooth_slopes(r, rng=None):
    """Kernel-smoothed direct slopes from per-run finite differences (optionally bootstrapped over runs)."""
    if rng is not None:
        r = resample_within(r, "s", rng)
    Ndx, _ = loclin(r.s, r.Ndx, FINE, bw=0.15, deg=1); Ndp, _ = loclin(r.s, r.Ndp, FINE, bw=0.15, deg=1)
    return dict(Ndx=Ndx, Ndp=Ndp, raw=r)


def singular(grad):
    """Convergence-stable singular strategy from a gradient on FINE (first + to - crossing; endpoints)."""
    if grad[0] <= 0: return 0.0
    if grad[-1] >= 0: return 1.0
    i = np.where((grad[:-1] > 0) & (grad[1:] <= 0))[0][0]
    return FINE[i] - grad[i] * (FINE[i + 1] - FINE[i]) / (grad[i + 1] - grad[i])


def gradient(m, dsl, a, drive):
    return (1 - a) * dsl["Ndx"] + a * m["dJ"] - ((1 - a) * dsl["Ndp"] + a * m["dP"]) / drive


def n_crossings(g, tol=1e-12):
    s = np.sign(np.where(np.abs(g) < tol, 0, g)); s = s[s != 0]
    return int((s[:-1] != s[1:]).sum())


def analyse_setting(S1, S2, w, N, B=200, seed=1):
    m = mono_curves(S1, w, N); dsl = direct_slopes(S2, w, N)
    rows = []
    for a in ALIGN:
        for dv in list(DRIVES) + [np.inf]:
            g = gradient(m, dsl, a, dv); s_ = singular(g)
            rows.append(dict(w=w, N=N, a=a, drive=dv, s_ss=s_, J_interp=float(np.interp(s_, FINE, m["J"])),
                             crossings=n_crossings(g)))
    est = pd.DataFrame(rows)
    rng = np.random.default_rng(seed); boot = []
    for b in range(B):
        mb = mono_curves(S1, w, N, rng); db = smooth_slopes(dsl["raw"], rng)
        for a in ALIGN:
            for dv in [10.0, 100.0, 1000.0, np.inf]:
                s_ = singular(gradient(mb, db, a, dv)); boot.append(dict(a=a, drive=dv, b=b, s_ss=s_, J=float(np.interp(s_, FINE, mb["J"]))))
    boot = pd.DataFrame(boot)
    ci = boot.groupby(["a", "drive"]).agg(s_lo=("s_ss", lambda v: np.quantile(v, .025)), s_hi=("s_ss", lambda v: np.quantile(v, .975)),
                                          J_lo=("J", lambda v: np.quantile(v, .025)), J_hi=("J", lambda v: np.quantile(v, .975))).reset_index()
    ci["w"], ci["N"] = w, N
    # alignment threshold for universal pushing at very high drive: (1-a) Ndx(1) + a J'(1) = 0
    Ndx1, dJ1 = dsl["Ndx"][-1], m["dJ"][-1]
    a_c = Ndx1 / (Ndx1 - dJ1) if dJ1 < 0 < Ndx1 else np.nan
    curves = pd.DataFrame(dict(w=w, N=N, s=FINE, J=m["J"], dJ=m["dJ"], P=m["P"], dP=m["dP"], Ndx=dsl["Ndx"], Ndp=dsl["Ndp"]))
    return est, ci, curves, dict(w=w, N=N, a_c=a_c, Ndx_at_1=Ndx1, dJ_at_1=dJ1,
                                 s_Jmax=float(FINE[np.argmax(m["J"])]), Jmax=float(m["J"].max()),
                                 J_at_0=float(m["J"][0]), J_at_1=float(m["J"][-1])), dsl["raw"]


def local_proxy(S1, w, N, a, mu=0.5, h=0.3, door=False):
    """High-drive local-game proxy: gradient of the one-step game averaged over conflict sizes (room-wide or exit cell)."""
    d = S1[(S1.w == w) & (S1.N == N)].groupby("s").sum(numeric_only=True)
    pre = "kd" if door else "kc"; sv = d.index.values; D = []
    for s in sv:
        n = np.array([0] + [d.loc[s, f"{pre}{k}"] for k in range(1, 10)], float); k = np.arange(10)
        q = np.where(k >= 2, k * n, 0); q = q / q.sum(); tot = 0.0
        for kk in range(2, 10):
            if q[kk] == 0: continue
            M = np.arange(kk); P = binom.pmf(M, kk - 1, s)
            A = (P * np.where(M == 0, 1 - (1 - h) / kk, (1 - mu) ** M / (M + 1))).sum()
            Bv = (P * np.where(M == 0, h, -mu * (1 - mu) ** np.maximum(M - 1, 0))).sum()
            tot += q[kk] * ((1 - a) * A + a * Bv)
        D.append(tot)
    D = np.array(D)
    if D[0] <= 0: return 0.0
    if D[-1] >= 0: return 1.0
    i = np.where((D[:-1] > 0) & (D[1:] <= 0))[0][0]
    return sv[i] - D[i] * (sv[i + 1] - sv[i]) / (D[i + 1] - D[i])


if __name__ == "__main__":
    DATA, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
    S1 = pd.read_csv(f"{DATA}/S1_monomorphic.csv"); S2 = pd.read_csv(f"{DATA}/S2_triads.csv")
    E, C, K, T, R = [], [], [], [], []
    for (w, N) in sorted(set(zip(S2.w, S2.N))):
        est, ci, curves, summ, raw = analyse_setting(S1, S2, w, N)
        for a in ALIGN:
            summ[f"room_proxy_s_a{a}"] = local_proxy(S1, w, N, a); summ[f"door_proxy_s_a{a}"] = local_proxy(S1, w, N, a, door=True)
        E.append(est); C.append(ci); K.append(curves); T.append(summ); raw["w"], raw["N"] = w, N; R.append(raw)
        print(f"w={w} N={N}: a_c={summ['a_c']:.3f}; s at max J={summ['s_Jmax']:.3f}", flush=True)
    pd.concat(E).to_csv(f"{OUT}/spatial_singular_strategies.csv", index=False)
    pd.concat(C).to_csv(f"{OUT}/spatial_singular_bootstrap_ci.csv", index=False)
    pd.concat(K).to_csv(f"{OUT}/spatial_gradient_components.csv", index=False)
    pd.DataFrame(T).to_csv(f"{OUT}/spatial_summary.csv", index=False)
    pd.concat(R).to_csv(f"{OUT}/spatial_direct_slopes_runs.csv", index=False)
