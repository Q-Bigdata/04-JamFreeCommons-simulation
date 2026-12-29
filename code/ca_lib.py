"""ctypes wrappers for the bottleneck automaton (ca.c, original; ca2.c, with per-agent accounting).

See the repository README for platform-specific build commands.
"""
import ctypes, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_dp = lambda t: np.ctypeslib.ndpointer(t, flags="C")
_lib2 = None


def _load2(path=None):
    global _lib2
    if _lib2 is None:
        name = "ca2.dll" if os.name == "nt" else "libca2.so"
        _lib2 = ctypes.CDLL(path or os.path.join(HERE, name))
        _lib2.run_ca2.restype = ctypes.c_int
        _lib2.run_ca2.argtypes = ([ctypes.c_int] * 4 + [_dp(np.float64), _dp(np.float64)] + [ctypes.c_int] * 2 +
                                  [ctypes.c_double] * 3 + [ctypes.c_ulonglong, ctypes.c_int, _dp(np.int32), _dp(np.int32),
                                  ctypes.c_int, _dp(np.int64), _dp(np.int64)] + [_dp(np.int64)] * 6 + [_dp(np.int32)])
    return _lib2


def run(s_int, s_door=None, w=1, Lx=21, Ly=20, T=6000, burn=500, mu=0.5, h=0.3, eps=0.05, seed=0,
        reinject=True, keep_exits=True, lib_path=None):
    """Run one simulation. s_int, s_door: per-agent push probabilities away from and at the exit.

    Returns a dict with exit times and agent ids (after burn-in), conflict-size counts (all cells, exit cells),
    per-agent counts (exits, contested participations, contested pushes, pushes met by another pusher,
    exit-cell participations and pushes) and each agent's first exit step.
    """
    lib = _load2(lib_path)
    s_int = np.ascontiguousarray(s_int, dtype=np.float64); N = len(s_int)
    s_door = s_int.copy() if s_door is None else np.ascontiguousarray(s_door, dtype=np.float64)
    maxe = ((T - burn) * w + 10) if keep_exits else 1
    et = np.zeros(maxe, np.int32); ei = np.zeros(maxe, np.int32)
    kc = np.zeros(10, np.int64); kd = np.zeros(10, np.int64)
    cnt = [np.zeros(N, np.int64) for _ in range(6)]; fe = np.zeros(N, np.int32)
    ne = lib.run_ca2(Lx, Ly, w, N, s_int, s_door, T, burn, mu, h, eps, seed, int(reinject), et, ei, maxe, kc, kd,
                     *cnt, fe)
    m = min(ne, maxe)
    return dict(n_exits_total=ne, exits_t=et[:m], exits_id=ei[:m], steps=T - burn, kc=kc, kc_door=kd,
                n_exit=cnt[0], n_conf=cnt[1], n_push=cnt[2], n_push_contact=cnt[3], n_dconf=cnt[4], n_dpush=cnt[5],
                first_exit=fe)
