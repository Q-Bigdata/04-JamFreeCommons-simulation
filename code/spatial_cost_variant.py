"""Robustness of the trajectory-level analysis to the cost rule (Supplementary Note 2).

Baseline: a contest cost c is paid for every push in a contested cell. Variant: c is paid only when the push meets
another pusher (a collision). The variant changes only the cost terms of the gradient, so results at unbounded drive
are identical by construction. Writes spatial_cost_variant.csv (w = 1, N = 160).
Usage: python spatial_cost_variant.py SIM_DIR OUT_DIR
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spatial_analysis import mono_curves, direct_slopes, gradient, singular, ALIGN, DRIVES, FINE

if __name__ == "__main__":
    SIM, OUT = sys.argv[1], sys.argv[2]
    os.makedirs(OUT, exist_ok=True)
    S1 = pd.read_csv(f"{SIM}/S1_monomorphic.csv"); S2 = pd.read_csv(f"{SIM}/S2_triads.csv")
    rows = []
    for rule, col in (("every contested push", "pushes"), ("collisions only", "pushes_contact")):
        s1 = S1.copy(); s2 = S2.copy(); s1["pushes"] = S1[col]; s2["pushes"] = S2[col]
        m = mono_curves(s1, 1, 160); d = direct_slopes(s2, 1, 160)
        for a in ALIGN:
            for dv in DRIVES:
                s_ = singular(gradient(m, d, a, dv))
                rows.append(dict(cost_rule=rule, a=a, drive=dv, s_ss=s_, J_interp=float(np.interp(s_, FINE, m["J"])), Jmax=float(m["J"].max())))
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/spatial_cost_variant.csv", index=False)
    for rule, g in R.groupby("cost_rule"):
        g1 = g[g.a == 1].sort_values("drive"); reach = g1[g1.J_interp >= 0.99 * g1.Jmax].drive.min()
        g100 = g[np.isclose(g.drive, 100)].set_index("a")
        print(f"{rule}: a=1 reaches 99% of max throughput at b/c = {reach:.3g}; at b/c = 100 s** =",
              {a: round(g100.s_ss[a], 3) for a in ALIGN}, "J/Jmax =", {a: round(g100.J_interp[a] / g100.Jmax[a], 3) for a in ALIGN})
