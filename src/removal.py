"""Predictions after the strongest supporters have been removed from the training set and the model has been trained again."""

import numpy as np, subsets, learners as L, mutual_attribution as M, internal_information as I, competing_methods as V
from comparison import TRAK
from sample_sizes import lasso
from results import write
from scipy.spatial.distance import cdist

KS = (5, 10, 20, 40)
SET = [15, 28, 31, 32, 182, 1049, 1053, 1475, 1494, 1590, 4534, 41027]


def one(d, k, n=250, Q=40, seeds=3):
    o = subsets.outputs_on_halves(d, k, N=200, M=200)
    X, y = o["X"], o["y"]
    Xe = o["Xe"][:Q]
    A = o["A"]
    F = o["F"].astype(float)
    F = np.c_[F[:, :n], F[:, n : n + Q]]
    R = {}
    reps = seeds if k == "network" else 1
    full = np.ones((1, n), bool)
    for N in (10, 50):
        R[f"Mutual, {N}"] = M.attribute(X, y, Xe, A[:N], F[:N, :n], F[:N, n:], k)
    _, mod = I.trained_models(k, X, y, A, Xe, 50)
    P = I.internal_affinities(k, X, y, A[:50], Xe, mod, lams=(1.0,))[0]
    if k == "network":
        R["TRAK"] = V.trak_library(X, y, Xe, mod, *TRAK)
        R["Influence function"] = P[0][:, n:]
    else:
        R["BoostIn"] = V.tree_library(X, y, Xe, A[:50], ("BoostInW1",))["BoostInW1"]
    At = A[:50] - A[:50].mean(0)
    R["LASSO datamodel"] = lasso(At, F[:50, n:] - F[:50, n:].mean(0))
    R["KNN-Shapley"] = V.knn_shapley(y, cdist(X, Xe))
    g = np.random.default_rng(d)
    f0 = np.mean([L.outputs(k, X, y, full, Xe, seed0=9000 + s)[0] for s in range(5 * reps)], 0)
    sg = np.sign(f0)
    rows = []
    R["Random"] = g.standard_normal((n, Q))
    same = (y[:, None] * 2 - 1) == sg[None]
    R["Random, same class"] = g.random((n, Q)) * sg[None] + 10 * same * sg[None]
    for m, T in R.items():
        o_ = np.argsort(-T * sg[None], 0)
        for c in KS:
            B = np.ones((Q, n), bool)
            for j in range(Q):
                B[j, o_[:c, j]] = False
            ok = np.array([1 < y[b].sum() < b.sum() - 1 for b in B])
            E = np.full(Q, np.nan)
            if ok.any():
                E[ok] = np.mean(
                    [
                        (
                            np.diag(L.outputs(k, X, y, B, Xe, seed0=9000 + 1000 * s))
                            if ok.all()
                            else np.array(
                                [
                                    (
                                        L.outputs(
                                            k, X, y, B[j][None], Xe[j][None], seed0=9000 + 1000 * s + j
                                        )[0, 0]
                                        if ok[j]
                                        else np.nan
                                    )
                                    for j in range(Q)
                                ]
                            )
                        )
                        for s in range(reps)
                    ],
                    0,
                )[ok]
            rows.append(
                dict(
                    did=d,
                    data=str(o["name"]),
                    kind=k,
                    method=m,
                    removed=c,
                    drop=float(np.nanmean(sg * (f0 - E))),
                    flip=float(np.nanmean((np.sign(E) != sg)[ok])),
                    used=int(ok.sum()),
                )
            )
    return rows


if __name__ == "__main__":
    write("removal", (q for k in ("network", "boosting") for d in SET for q in one(d, k)))
