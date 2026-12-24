"""Number of trained models and number of training examples."""

import numpy as np, subsets, mutual_attribution as M, internal_information as I, competing_methods as V
from scipy.spatial.distance import cdist
from comparison import TRAK, score
from results import write
from sklearn.linear_model import RidgeCV

TABLES = [28, 32, 182, 1053, 1461, 1475, 1497, 1590, 4534, 41027]


def one(d, k, n, Ns, full):
    """LDS for several numbers of models. full: all methods for every number of models."""
    o = subsets.outputs_on_halves(d, k, N=200, M=200, n=n)
    X, y, Xe = o["X"], o["y"], o["Xe"]
    rows = []
    F0 = o["F"].astype(float)
    mod = None

    def add(m, N, T):
        rows.append(dict(did=d, data=str(o["name"]), kind=k, n=n, N=N, method=m, lds=score(o, T, n)))

    for N in Ns:
        A, F = o["A"][:N], F0[:N]
        T, i = M.attribute(X, y, Xe, A, F[:, :n], F[:, n:], k, details=True)
        add("Mutual", N, T)
        add("Shared affinity", N, i["shared"][:, n:])
        At = A - A.mean(0)
        Ye = F[:, n:] - F[:, n:].mean(0)
        add(
            "Ridge datamodel",
            N,
            RidgeCV(alphas=np.logspace(-1, 4, 16), alpha_per_target=True).fit(At, Ye).coef_.T,
        )
        if full or N == 50:
            if N >= 10:
                add("LASSO datamodel", N, lasso(At, Ye))
            if k != "boosting":
                if mod is None:
                    mod = I.trained_models(k, X, y, o["A"], Xe, max(Ns) if full else 50)[1]
                P = I.internal_affinities(k, X, y, A, Xe, mod[:N], lams=(1.0,))[0]
                add("Influence function", N, P[3 if k == "svm" else 0][:, n:])
            if k == "network":
                add("TRAK", N, V.trak_library(X, y, Xe, mod[:N], *TRAK))
            if k == "boosting":
                add("BoostIn, leaf weighted", N, V.tree_library(X, y, Xe, A, ("BoostInW1",))["BoostInW1"])
    add("KNN-Shapley", 0, V.knn_shapley(y, cdist(X, Xe)))
    return rows


def lasso(At, Ye):
    """LASSO datamodel with a penalty chosen by cross-validation for each test point."""
    from sklearn.linear_model import lasso_path

    N, n = At.shape
    T = np.empty((n, Ye.shape[1]))
    fo = np.arange(N) % 4
    g = np.geomspace(1, 0.03, 8)
    for j in range(Ye.shape[1]):
        mx = np.abs(At.T @ Ye[:, j]).max() / N
        e = np.zeros(8)
        for q in range(4):
            a = fo != q
            c = lasso_path(At[a], Ye[a, j], alphas=g * mx, max_iter=200, tol=1e-3)[1]
            e += ((At[~a] @ c - Ye[~a, j][:, None]) ** 2).sum(0)
        T[:, j] = lasso_path(At, Ye[:, j], alphas=g * mx, max_iter=200, tol=1e-3)[1][:, e.argmin()]
    return T


if __name__ == "__main__":
    problems = [
        (d, k, n)
        for n in (125, 250, 500, 1000, 2000)
        for d in (TABLES if n <= 500 else TABLES[1::2] + TABLES[:1])
        for k in ("network", "boosting", "svm")
    ]
    write(
        "sample_sizes",
        (
            q
            for d, k, n in problems
            for q in one(d, k, n, (5, 10, 20, 50, 100, 200) if n <= 500 else (10, 50), n == 500)
        ),
    )
