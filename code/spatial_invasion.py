"""Trajectory-level evolutionary analysis of the bottleneck automaton: simulation runs.

Writes run-level CSV files to ./out_spatial/ (or the folder given with --out):
  S1_monomorphic.csv  homogeneous populations: exits, contested pushes and exit-cell conflicts per run
  S2_triads.csv       residents at s with rare mutants at s - d and s + d: per-capita exits and pushes by type
  S2_doorsplit.csv    as S2 at w = 1, N = 160, with mutants deviating only at the exit or only away from it
  S4_evacuation.csv   finite evacuation (no reinjection): first-exit step and pushes for each agent type
  S5_tails.csv        long single runs: inter-exit intervals (counts by interval length)
Usage:
  python spatial_invasion.py [--quick] [--out DIR] [--procs P]
Requires libca2.so built from ca2.c in this folder (see ca_lib.py).
"""
import argparse, os, sys, time, itertools
import numpy as np, pandas as pd
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ca_lib

SETTINGS = [(1, 80), (1, 160), (1, 240), (2, 160), (2, 240), (3, 160), (3, 240)]   # (exit width, agents)
MU, H, EPS = 0.5, 0.3, 0.05


def seed_of(*parts):
    x = 0
    for p in parts: x = (x * 1000003 + int(p)) % (2 ** 61 - 1)
    return x


def job_mono(args):
    w, N, si, s, sd, T, burn = args
    seed = 100000 * w + 1000 * si + sd if N == 160 else seed_of(11, w, N, si, sd)   # N = 160 reproduces E1 exactly
    o = ca_lib.run(np.full(N, s), w=w, T=T, burn=burn, mu=MU, h=H, eps=EPS, seed=seed, keep_exits=False)
    kd = o["kc_door"]
    return dict(w=w, N=N, s=s, seed=sd, steps=o["steps"], exits=int(o["n_exit"].sum()), pushes=int(o["n_push"].sum()),
                pushes_contact=int(o["n_push_contact"].sum()), conf_part=int(o["n_conf"].sum()),
                door_conf_part=int(o["n_dconf"].sum()), door_pushes=int(o["n_dpush"].sum()),
                **{f"kc{k}": int(o["kc"][k]) for k in range(1, 10)}, **{f"kd{k}": int(kd[k]) for k in range(1, 10)})


def triad_vectors(N, s, d, nm):
    sp, sm_ = min(1.0, s + d), max(0.0, s - d)
    if sp == s: types = [("res", s, N - 2 * nm), ("minus", sm_, 2 * nm)]
    elif sm_ == s: types = [("res", s, N - 2 * nm), ("plus", sp, 2 * nm)]
    else: types = [("res", s, N - 2 * nm), ("plus", sp, nm), ("minus", sm_, nm)]
    sv, lab = [], []
    for name, val, n in types: sv += [val] * n; lab += [name] * n
    return np.array(sv), np.array(lab)


def job_triad(args):
    w, N, si, s, sd, T, burn, d, nm, mode = args
    sv, lab = triad_vectors(N, s, d, nm)
    if mode == "both": s_int, s_door = sv, sv
    elif mode == "door": s_int, s_door = np.full(N, s), sv          # mutants deviate only at the exit
    else: s_int, s_door = sv, np.full(N, s)                          # mutants deviate only away from the exit
    seed = seed_of(22, w, N, si, sd, {"both": 0, "door": 1, "int": 2}[mode])
    o = ca_lib.run(s_int, s_door, w=w, T=T, burn=burn, mu=MU, h=H, eps=EPS, seed=seed, keep_exits=False)
    rows = []
    for name in np.unique(lab):
        m = lab == name
        rows.append(dict(w=w, N=N, s=s, seed=sd, mode=mode, type=name, s_type=float(sv[m][0]), n=int(m.sum()),
                         steps=o["steps"], exits=int(o["n_exit"][m].sum()), pushes=int(o["n_push"][m].sum()),
                         pushes_contact=int(o["n_push_contact"][m].sum()), conf_part=int(o["n_conf"][m].sum()),
                         door_conf_part=int(o["n_dconf"][m].sum()), door_pushes=int(o["n_dpush"][m].sum())))
    return rows


def job_evac(args):
    si, s, sd, d, nm, N = args
    sv, lab = triad_vectors(N, s, d, nm)
    o = ca_lib.run(sv, w=1, T=20000, burn=0, mu=MU, h=H, eps=EPS, seed=seed_of(44, si, sd), reinject=False, keep_exits=False)
    rows = []
    for name in np.unique(lab):
        m = lab == name
        rows.append(dict(s=s, seed=sd, type=name, s_type=float(sv[m][0]), n=int(m.sum()),
                         t_exit_sum=int(o["first_exit"][m].sum()), t_exit_all=" ".join(map(str, o["first_exit"][m])),
                         pushes=int(o["n_push"][m].sum())))
    return rows


def job_tail(args):
    s, T, burn = args
    o = ca_lib.run(np.full(160, s), w=1, T=T, burn=burn, mu=MU, h=H, eps=EPS, seed=777 + int(round(1000 * s)))
    v = np.diff(o["exits_t"]); u, c = np.unique(v, return_counts=True)
    return [dict(s=s, interval=int(a), count=int(b), runs=1, steps=T - burn) for a, b in zip(u, c)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="out_spatial"); ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    q = a.quick
    sgrid1 = np.round(np.linspace(0, 1, 11 if q else 41), 4); seeds1 = 2 if q else 10; T1, B1 = (3000, 300) if q else (10000, 1000)
    sgrid2 = np.round(np.linspace(0, 1, 6 if q else 21), 4); seeds2 = 3 if q else 24; T2, B2 = (6000, 500) if q else (30000, 1000)
    D, NM = 0.1, 10
    settings = SETTINGS[:2] if q else SETTINGS
    with Pool(a.procs) as pool:
        jobs = [(w, N, si, s, sd, T1, B1) for (w, N) in settings for si, s in enumerate(sgrid1) for sd in range(seeds1)]
        pd.DataFrame(pool.map(job_mono, jobs, chunksize=8)).to_csv(f"{a.out}/S1_monomorphic.csv", index=False)
        print(f"S1 done ({len(jobs)} runs, {time.time()-t0:.0f} s)", flush=True)
        jobs = [(w, N, si, s, sd, T2, B2, D, NM, "both") for (w, N) in settings for si, s in enumerate(sgrid2) for sd in range(seeds2)]
        pd.DataFrame(list(itertools.chain(*pool.map(job_triad, jobs, chunksize=4)))).to_csv(f"{a.out}/S2_triads.csv", index=False)
        print(f"S2 done ({len(jobs)} runs, {time.time()-t0:.0f} s)", flush=True)
        jobs = [(1, 160, si, s, sd, T2, B2, D, NM, mode) for mode in ("door", "int") for si, s in enumerate(sgrid2) for sd in range(seeds2)]
        pd.DataFrame(list(itertools.chain(*pool.map(job_triad, jobs, chunksize=4)))).to_csv(f"{a.out}/S2_doorsplit.csv", index=False)
        print(f"S2 door/interior split done ({len(jobs)} runs, {time.time()-t0:.0f} s)", flush=True)
        jobs = [(si, s, sd, D, NM, 160) for si, s in enumerate(np.round(np.linspace(0, 1, 11), 4)) for sd in range(60 if q else 600)]
        pd.DataFrame(list(itertools.chain(*pool.map(job_evac, jobs, chunksize=20)))).to_csv(f"{a.out}/S4_evacuation.csv", index=False)
        print(f"S4 done ({len(jobs)} runs, {time.time()-t0:.0f} s)", flush=True)
        jobs = [(s, 20000 if q else 200000, 2000) for s in [0.0, 0.25, 0.375, 0.5, 0.75, 1.0]]
        pd.DataFrame(list(itertools.chain(*pool.map(job_tail, jobs)))).to_csv(f"{a.out}/S5_tails.csv", index=False)
        print(f"S5 done ({time.time()-t0:.0f} s)", flush=True)
