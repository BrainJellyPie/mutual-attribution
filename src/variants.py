"""Variants of mutual attribution and of the influence function, with 10 and 50 models."""

import numpy as np, data, subsets, learners as L, mutual_attribution as M, internal_information as I
from scipy.optimize import nnls
from comparison import score
from results import write

MATCHING = dict(
    logistic=("linear",),
    svm=("gaussian", "input-output"),
    network=("ntk",),
    boosting=("forest",),
    forest=("forest",),
)


def one(d, k, n=250):
    o = subsets.outputs_on_halves(d, k, N=200, M=200, n=n)
    X, y, Xe = o["X"], o["y"], o["Xe"]
    rows = []
    for N in (10, 50):
        A, F = o["A"][:N], o["F"][:N].astype(float)
        a = (X, y, Xe, A, F[:, :n], F[:, n:])
        P = L.prob(k, F[:, :n])
        r = M.strengths(y, P, A)
        K0 = M.base_affinities(X, y, Xe, F[:, :n].mean(0), F[:, n:].mean(0))
        K1 = M.candidate_affinities(K0, P.mean(0), n, A.mean())
        add = lambda m, T: rows.append(
            dict(did=d, data=str(o["name"]), kind=k, N=N, method=m, lds=score(o, T, n))
        )
        T, inf = M.attribute(*a, k, Ks=K1, base=K0, details=True)
        add("full method", T)
        add("shared affinity only", inf["shared"][:, n:])
        add("symmetric residual part", M.attribute(*a, k, Ks=K1, base=K0, symmetric=True))
        Q0 = {q: v for q, v in K0.items() if not q.startswith(MATCHING[k])}
        Q1 = {q: v for q, v in K1.items() if not q.startswith(MATCHING[k])}
        T, inf = M.attribute(*a, k, Ks=Q1, base=Q0, details=True)
        add("matching affinity omitted", T)
        add("matching affinity omitted, shared affinity only", inf["shared"][:, n:])
        add("single Gaussian affinity", r[:, None] * K1["gaussian 0.6, screened 0.1"][:n, n:])
        H = M.contrasts(N)
        At, Yt, Ye = H @ A.astype(float), H @ F[:, :n], H @ F[:, n:]

        def fit(rowsT, rowsY):
            Z = np.stack([q.ravel() for q in rowsT], 1)
            s = np.sqrt((Z * Z).mean(0)) + 1e-12
            Z = Z / s
            return nnls(Z.T @ Z + 1e-6 * len(Z) * np.eye(Z.shape[1]), Z.T @ rowsY.ravel())[0] / s

        names = list(K1)
        w = fit([At @ (r[:, None] * K1[q][:n, n:]) for q in names], Ye)
        add("fitted at test points", r[:, None] * sum(b * K1[q][:n, n:] for b, q in zip(w, names)))
        g = np.random.default_rng(0)
        up = np.triu(np.ones((n, n), bool), 1)
        fl = g.random((n, n)) < 0.5
        one_way = (up & fl) | (up & ~fl).T  # a random direction of every pair
        w = fit(
            [At @ (r[:, None] * K1[q][:n, :n] * one_way) for q in names]
            + [At @ (r[:, None] * K1[q][:n, :n] * one_way.T) for q in names]
            + [At * np.abs(r)[None]],
            Yt,
        )
        m = len(names)
        add("two sets of weights", r[:, None] * sum(b * K1[q][:n, n:] for b, q in zip(w[:m], names)))
        if k in ("logistic", "svm", "network") and N == 50:
            mod = I.trained_models(k, X, y, o["A"], Xe, N)[1]
            Pi, Ki = I.internal_affinities(k, X, y, A, Xe, mod, lams=(1.0,))
            j = dict(network=0, logistic=0, svm=1)[k]
            add("influence, training errors", Pi[3 if k == "svm" else 0][:, n:])
            add("influence, strengths", r[:, None] * Ki[j][:n, n:])
    return rows


if __name__ == "__main__":
    write("variants", (q for k in L.KINDS for d in data.TEST for q in one(d, k)))
