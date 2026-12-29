"""Follow-up runs and analyses for the trajectory-level analysis (Methods, 'Trajectory-level selection analysis').

Needs the CSVs of spatial_invasion.py and spatial_analysis.py. Writes to OUT:
  S3_throughput_at_singular.csv  throughput simulated at the singular strategy s**(a, b/c), w = 1, N = 160
  S6_where_pushing_costs.csv     homogeneous runs in which only exit-cell or only interior push probability varies
  doorsplit_direct_gain.csv      direct (private) gains of rare mutants deviating at the exit only, away from it only, or both
  evacuation_selection.csv       finite evacuation: rare mutants' mean exit step and discounted payoff
  tails_summary.csv              inter-exit intervals: share of long intervals, longest interval, geometric decay ratio
  S7_friction_hesitation.csv     alignment threshold and high-drive loss for nine combinations of friction and hesitation
Usage: python spatial_followup.py SIM_DIR ANALYSIS_DIR OUT_DIR [--procs P] [--e4 CSV]
"""
import os, sys, argparse
import numpy as np, pandas as pd
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ca_lib
from spatial_analysis import direct_slopes, FINE
from spatial_invasion import seed_of, MU, H, EPS


def job_s3(args):
    s, sd = args
    o = ca_lib.run(np.full(160, s), w=1, T=10000, burn=1000, mu=MU, h=H, eps=EPS, seed=seed_of(33, int(round(s * 1e6)), sd), keep_exits=False)
    return dict(s=s, seed=sd, J=o["n_exit"].sum() / o["steps"], P=o["n_push"].sum() / o["steps"])


def job_s6(args):
    where, s, sd = args
    s0 = 0.35                                                        # throughput-maximizing propensity (Fig. 3)
    s_int, s_door = (np.full(160, s0), np.full(160, s)) if where == "exit" else (np.full(160, s), np.full(160, s0))
    o = ca_lib.run(s_int, s_door, w=1, T=10000, burn=1000, mu=MU, h=H, eps=EPS, seed=seed_of(66, where == "exit", int(round(s * 1000)), sd), keep_exits=False)
    return dict(where=where, s=s, seed=sd, J=o["n_exit"].sum() / o["steps"])


def job_s7(args):
    mu, h, sd = args
    sv = np.r_[np.full(140, 1.0), np.full(20, 0.9)]                  # residents at s = 1, rare mutants at s = 0.9
    o = ca_lib.run(sv, w=1, T=30000, burn=1000, mu=mu, h=h, eps=EPS, seed=seed_of(77, int(mu * 10), int(h * 10), sd), keep_exits=False)
    x = o["n_exit"] / o["steps"]
    return dict(mu=mu, h=h, seed=sd, Ndx=160 * (x[:140].mean() - x[140:].mean()) / 0.1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("sim"); ap.add_argument("ana"); ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--e4", default=os.path.join(HERE, "..", "data", "E4_sensitivity_curves.csv"),
                    help="Friction/hesitation input CSV. Defaults to the bundled E4 results.")
    a = ap.parse_args()
    E4 = pd.read_csv(a.e4)
    os.makedirs(a.out, exist_ok=True)

    # S3: simulate throughput at each singular strategy (w = 1, N = 160)
    E = pd.read_csv(f"{a.ana}/spatial_singular_strategies.csv"); E = E[(E.w == 1) & (E.N == 160)]
    svals = np.unique(np.round(E.s_ss.values, 4))
    with Pool(a.procs) as pool:
        r3 = pd.DataFrame(pool.map(job_s3, [(s, sd) for s in svals for sd in range(10)], chunksize=10))
        r6 = pd.DataFrame(pool.map(job_s6, [(wh, s, sd) for wh in ("exit", "interior") for s in np.round(np.linspace(0, 1, 11), 2) for sd in range(10)], chunksize=10))
        r7 = pd.DataFrame(pool.map(job_s7, [(mu, h, sd) for mu in (0.3, 0.5, 0.7) for h in (0.1, 0.3, 0.5) for sd in range(24)], chunksize=8))
    g3 = r3.groupby("s").agg(J=("J", "mean"), J_se=("J", lambda v: v.std(ddof=1) / np.sqrt(len(v)))).reset_index()
    E["s_r"] = np.round(E.s_ss, 4)
    S3 = E.merge(g3, left_on="s_r", right_on="s", suffixes=("", "_sim"))[["a", "drive", "s_ss", "J", "J_se", "J_interp"]]
    S3.sort_values(["a", "drive"]).to_csv(f"{a.out}/S3_throughput_at_singular.csv", index=False)
    r6.groupby(["where", "s"]).agg(J=("J", "mean"), J_se=("J", lambda v: v.std(ddof=1) / np.sqrt(len(v)))).reset_index() \
      .to_csv(f"{a.out}/S6_where_pushing_costs.csv", index=False)

    # Door/interior split of the private gain (w = 1, N = 160)
    S2 = pd.read_csv(f"{a.sim}/S2_triads.csv"); D = pd.read_csv(f"{a.sim}/S2_doorsplit.csv")
    out = []
    for mode, src in (("both", S2), ("exit only", D), ("interior only", D)):
        m = {"both": "both", "exit only": "door", "interior only": "int"}[mode]
        r = direct_slopes(src, 1, 160, mode=m)["raw"]
        g = r.groupby("s").agg(Ndx=("Ndx", "mean"), Ndx_se=("Ndx", lambda v: v.std(ddof=1) / np.sqrt(len(v))),
                               Ndp=("Ndp", "mean")).reset_index(); g["deviation"] = mode; out.append(g)
    pd.concat(out).to_csv(f"{a.out}/doorsplit_direct_gain.csv", index=False)

    # Finite evacuation: does a rare mutant that pushes more leave earlier?
    V = pd.read_csv(f"{a.sim}/S4_evacuation.csv"); rows = []
    for (s, sd), g in V.groupby(["s", "seed"]):
        t = g.set_index("type"); times = {k: np.array(t.loc[k, "t_exit_all"].split(), float) for k in t.index}
        hi = "plus" if "plus" in t.index else "res"; lo = "minus" if "minus" in t.index else "res"
        ds = t.s_type[hi] - t.s_type[lo]; rec = dict(s=s, seed=sd, dmean_t=(times[hi].mean() - times[lo].mean()) / ds,
                                                    t_res=times["res"].mean(), t_last=max(v.max() for v in times.values()))
        for delta in (0.95, 0.99, 0.999):
            rec[f"dW_delta{delta}"] = (np.mean(delta ** times[hi]) - np.mean(delta ** times[lo])) / ds
        rows.append(rec)
    R = pd.DataFrame(rows)
    agg = {c: (c, "mean") for c in R.columns if c not in ("s", "seed")}
    agg.update({c + "_se": (c, lambda v: v.std(ddof=1) / np.sqrt(len(v))) for c in R.columns if c.startswith(("dW", "dmean"))})
    R.groupby("s").agg(**agg).reset_index().to_csv(f"{a.out}/evacuation_selection.csv", index=False)

    # Tails of inter-exit intervals
    T = pd.read_csv(f"{a.sim}/S5_tails.csv"); rows = []
    for s, g in T.groupby("s"):
        g = g.sort_values("interval"); n = g["count"].sum(); surv = np.array([g["count"][g.interval >= t].sum() for t in range(1, 41)]) / n
        tau = np.arange(1, 41); ok = (tau >= 5) & (surv > 0) & (np.roll(surv, -1) > 0) & (tau < 40)
        slope = np.polyfit(tau[ok], np.log(surv[ok]), 1)[0] if ok.sum() >= 3 else np.nan
        rows.append(dict(s=s, intervals=int(n), share_over5=float(g["count"][g.interval > 5].sum() / n),
                         longest=int(g.interval.max()), decay_ratio=float(np.exp(slope)), steps=int(g.steps.iloc[0])))
    pd.DataFrame(rows).to_csv(f"{a.out}/tails_summary.csv", index=False)
    # Friction and hesitation: spatial threshold a_c = Ndx(1) / (Ndx(1) - J'(1)) and high-drive losses
    from spatial_analysis import loclin
    rows = []
    for (mu, h), g in E4.groupby(["mu", "h"]):
        Jf, dJ = loclin(g.s, g.J, FINE); n = r7[(r7.mu == mu) & (r7.h == h)].Ndx
        rows.append(dict(mu=mu, h=h, Ndx_at_1=n.mean(), Ndx_se=n.std(ddof=1) / np.sqrt(len(n)), dJ_at_1=dJ[-1],
                         a_c=n.mean() / (n.mean() - dJ[-1]) if dJ[-1] < 0 < n.mean() else np.nan,
                         s_Jmax=FINE[Jf.argmax()], Jmax=Jf.max(), J_at_1=Jf[-1], loss_a0_pct=100 * (1 - Jf[-1] / Jf.max())))
    pd.DataFrame(rows).to_csv(f"{a.out}/S7_friction_hesitation.csv", index=False)
    print("done")
