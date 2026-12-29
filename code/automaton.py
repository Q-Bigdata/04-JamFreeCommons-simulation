"""Bottleneck cellular automaton (original core, ca.c): homogeneous runs (E1), mixed populations (E2) and
friction/hesitation curves (E4). The selection analysis and the long-run interval tails are in spatial_invasion.py,
spatial_analysis.py and spatial_followup.py, which use the extended core ca2.c (identical trajectories when push
probabilities do not depend on location).

Compile the C core first:
    See the repository README for platform-specific build commands.
Then run:
    python automaton.py            # full experiments (a few minutes on one core)
    python automaton.py --quick --out smoke-output
Outputs CSV files in the directory passed to --out (default: ./out/).
"""
import argparse
import ctypes, os, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
name = "ca.dll" if os.name == "nt" else "libca.so"
lib = ctypes.CDLL(os.path.join(HERE, name))
lib.run_ca.restype = ctypes.c_int
lib.run_ca.argtypes = [ctypes.c_int] * 4 + [np.ctypeslib.ndpointer(np.float64, flags="C")] + [ctypes.c_int] * 2 + \
    [ctypes.c_double] * 3 + [ctypes.c_ulonglong, np.ctypeslib.ndpointer(np.int32, flags="C"),
                             np.ctypeslib.ndpointer(np.int32, flags="C"), ctypes.c_int,
                             np.ctypeslib.ndpointer(np.int64, flags="C"), np.ctypeslib.ndpointer(np.int64, flags="C")]


def run_c(s_vec, w=1, Lx=21, Ly=20, T=6000, burn=500, mu=0.5, h=0.3, eps=0.05, seed=0):
    s_vec = np.ascontiguousarray(s_vec, dtype=np.float64); N = len(s_vec)
    maxe = (T - burn) * w + 10
    et = np.zeros(maxe, np.int32); ei = np.zeros(maxe, np.int32)
    kc = np.zeros(10, np.int64); kd = np.zeros(10, np.int64)
    ne = lib.run_ca(Lx, Ly, w, N, s_vec, T, burn, mu, h, eps, seed, et, ei, maxe, kc, kd)
    return dict(exits_t=et[:ne], exits_id=ei[:ne], steps=T - burn, kc=kc, kc_door=kd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the original bottleneck simulations.")
    parser.add_argument("--quick", action="store_true", help="Use a reduced grid and fewer steps for a smoke test.")
    parser.add_argument("--out", type=Path, default=Path("out"), help="Directory for experiment CSV files.")
    args = parser.parse_args()
    quick, out = args.quick, args.out
    out.mkdir(parents=True, exist_ok=True)
    N_AG = 160
    T, BURN, SEEDS = (2000, 200, 2) if quick else (10000, 1000, 10)
    s_grid = np.round(np.linspace(0, 1, 11 if quick else 41), 4)
    t0 = time.time()

    # Experiment 1: homogeneous populations, door widths 1-3
    rows, kc_store = [], {}
    for w in [1, 2, 3]:
        for si, s in enumerate(s_grid):
            kacc = np.zeros(10, np.int64)
            for sd in range(SEEDS):
                o = run_c(np.full(N_AG, s), w=w, T=T, burn=BURN, seed=100000 * w + 1000 * si + sd)
                tau = np.diff(o["exits_t"]); kacc += o["kc"]
                rows.append(dict(w=w, s=s, seed=sd, J=len(o["exits_t"]) / o["steps"], tau_mean=tau.mean(),
                                 frac_tau_gt5=(tau > 5).mean(), tau_p99=np.percentile(tau, 99), tau_max=tau.max()))
            kc_store[(w, s)] = kacc
    E1 = pd.DataFrame(rows); E1.to_csv(out / "E1_throughput_vs_s.csv", index=False)
    summ = E1.groupby(["w", "s"]).agg(J=("J", "mean"), Jsd=("J", "std"), fgt5=("frac_tau_gt5", "mean"),
                                      p99=("tau_p99", "mean")).reset_index()
    summ["Jse"] = summ.Jsd / np.sqrt(SEEDS); summ.to_csv(out / "E1_throughput_summary.csv", index=False)
    pd.DataFrame([dict(w=w, s=s, **{f"k{k}": int(kc_store[(w, s)][k]) for k in range(1, 10)}) for (w, s) in kc_store]
                 ).to_csv(out / "E1_conflict_sizes.csv", index=False)
    for w in [1, 2, 3]:
        d = summ[summ.w == w].reset_index(drop=True); i = d.J.idxmax()
        print(f"E1 w={w}: Jmax={d.J.max():.3f} at s={d.s[i]:.3f}; J(s=1)={d.J.iloc[-1]:.3f}; drop {100*(1-d.J.iloc[-1]/d.J.max()):.1f}%")
    # Experiment 2: mixed populations of pushers (s=1) and restrained agents (automaton optimum)
    s_res = float(summ[summ.w == 1].sort_values("J").s.iloc[-1])
    rows = []
    for fi, f in enumerate(np.round(np.linspace(0, 1, 11), 2)):
        npush = int(round(f * N_AG))
        for sd in range(SEEDS):
            svec = np.r_[np.ones(npush), np.full(N_AG - npush, s_res)]
            o = run_c(svec, w=1, T=2 * T, burn=BURN, seed=900000 + fi * 100 + sd)
            ids, steps = o["exits_id"], o["steps"]
            rows.append(dict(f_push=f, seed=sd, J=len(ids) / steps,
                             rate_pusher=(ids < npush).sum() / (npush * steps) if npush else np.nan,
                             rate_restrained=(ids >= npush).sum() / ((N_AG - npush) * steps) if npush < N_AG else np.nan))
    pd.DataFrame(rows).to_csv(out / "E2_mixed_population.csv", index=False)

    # Experiment 4: sensitivity to friction and hesitation
    s21 = np.round(np.linspace(0, 1, 11 if quick else 21), 3)
    rows_s = []
    for mu_ in [0.3, 0.5, 0.7]:
        for h_ in [0.1, 0.3, 0.5]:
            for si, s in enumerate(s21):
                Js = []
                for sd in range(2 if quick else 5):
                    o = run_c(np.full(N_AG, s), w=1, T=T, burn=BURN, mu=mu_, h=h_,
                              seed=700000 + int(mu_ * 10) * 10000 + int(h_ * 10) * 1000 + si * 10 + sd)
                    Js.append(len(o["exits_t"]) / o["steps"])
                rows_s.append(dict(mu=mu_, h=h_, s=s, J=np.mean(Js)))
    pd.DataFrame(rows_s).to_csv(out / "E4_sensitivity_curves.csv", index=False)
    print(f"total runtime {time.time()-t0:.1f} s")
