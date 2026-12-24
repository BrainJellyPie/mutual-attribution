"""Outputs of models trained on random halves: one set for the attribution methods and a separate held-out set for the evaluation."""

import os, numpy as np, data, learners as L
from results import CACHE


def outputs_on_halves(did, kind, seed=1, n=250, m=150, N=200, M=200, reps=None, **kw):
    """N models for the methods and M held-out halves; the outputs of the held-out halves are means over reps trained models."""
    p = f"{CACHE}/{did}_{kind}_{seed}_{n}_{N}_{M}.npz"
    if os.path.exists(p):
        z = np.load(p)
        return {k: z[k] for k in z.files}
    X, y, Xe, ye, name = data.table(did, seed, n, m)
    rng = np.random.default_rng(7919 * seed + did)
    A = L.halves(rng, N + M, y)
    XX = np.r_[X, Xe]
    F = L.outputs(kind, X, y, A[:N], XX, seed0=0, **kw)
    reps = (5 if kind == "network" else 2) if reps is None and kind in L.RANDOM else (reps or 1)
    G = np.mean([L.outputs(kind, X, y, A[N:], XX, seed0=100000 * (r + 1), **kw) for r in range(reps)], 0)
    o = dict(
        X=X, y=y, Xe=Xe, ye=ye, A=A[:N], F=F.astype(np.float32), Av=A[N:], Fv=G.astype(np.float32), name=name
    )
    np.savez(p, **o)
    return o
