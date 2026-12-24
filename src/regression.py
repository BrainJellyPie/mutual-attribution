"""Regression with neural networks and boosted trees, and pulls on predicted house values in California."""

import sys, numpy as np, data, learners as L, mutual_attribution as M, internal_information as I
from influence import pulls
from sample_sizes import lasso
from competing_methods import EXT
from results import OUT, write
from scipy.spatial.distance import cdist
from sklearn.linear_model import RidgeCV

TABLES = [189, 216, 225, 287, 308, 507, 537, 562]


def table(did, seed, n, m):
    X, y, name = data.oml(did)
    y = y.astype(float)
    rng = np.random.default_rng(1000 * seed + did)
    i = rng.permutation(len(X))[: n + m]
    X, y = X[i].astype(float), y[i]
    y = np.log(y) if did == 537 else y
    s = X[:n].std(0)
    k = s > 1e-9
    X = np.clip((X[:, k] - X[:n, k].mean(0)) / s[k], -6, 6)
    y = (y - y[:n].mean()) / y[:n].std()
    return X[:n], y[:n], X[n:], y[n:], name


def halves(rng, N, n):
    return np.stack([np.isin(np.arange(n), rng.permutation(n)[: n // 2]) for _ in range(N)])


def outputs(kind, X, y, A, Xe, seed0=0):
    return (
        L.network(X, y, A, Xe, seed0 + np.arange(len(A)), loss="square")[0]
        if kind == "network"
        else L.boosting(X, y, A, Xe, params=dict(objective="regression"))[0]
    )


def one(did, kind, n=250, m=150, N=50, MM=200):
    X, y, Xe, ye, name = table(did, 1, n, m)
    rng = np.random.default_rng(did)
    A = halves(rng, N + MM, n)
    XX = np.r_[X, Xe]
    F = outputs(kind, X, y, A[:N], XX)
    G = np.mean(
        [outputs(kind, X, y, A[N:], XX, 1000 * (r + 1)) for r in range(5 if kind == "network" else 1)], 0
    )
    rows = []
    a = (X, y, Xe)
    add = lambda m_, T, N_=N: rows.append(
        dict(
            group="regression",
            did=did,
            data=name,
            kind=kind,
            method=m_,
            N=N_,
            lds=M.lds(T, A[N:], G[:, n:]),
            r2=float(1 - ((G[:, n:].mean(0) - ye) ** 2).mean() / ye.var()),
        )
    )
    for q in (10, N):
        add("Mutual", M.attribute(*a, A[:q], F[:q, :n], F[:q, n:], kind, task="regression"), q)
    At = A[:N] - A[:N].mean(0)
    Ye = F[:, n:] - F[:, n:].mean(0)
    add("Data Banzhaf", At.T @ Ye)
    add("Ridge datamodel", RidgeCV(alphas=np.logspace(-1, 4, 16), alpha_per_target=True).fit(At, Ye).coef_.T)
    add("LASSO datamodel", lasso(At, Ye))
    D = cdist(X, Xe)
    med = np.median(cdist(X, X))
    add("Nearest neighbors", y[:, None] * np.exp(-0.5 * (D / (0.3 * med)) ** 2))
    if kind == "network":
        par = L.network(X, y, A[:N], XX, np.arange(N), loss="square", keep=True, chunk=200)[1]
        P = 0.0
        for q, f, p in zip(A[:N], F, par):
            S = np.where(q)[0]
            P = (
                P
                + (y - f[:n])[:, None] * I.damped(I.tangent(p, XX)[1], S, np.ones(len(S)), (1.0,))[0][:n] / N
            )
        add("Influence function, 50 models", P[:, n:])
    else:
        sys.path.insert(0, f"{EXT}/tree_influence")
        import lightgbm as lgb, tree_influence.explainers as E

        T = np.zeros((n, m))
        c = np.zeros(n)
        for q in A[:N]:
            S = np.where(q)[0]
            mod = lgb.LGBMRegressor(
                n_estimators=40,
                verbose=-1,
                n_jobs=1,
                num_leaves=8,
                min_child_samples=5,
                learning_rate=0.15,
                deterministic=True,
                force_col_wise=True,
                random_state=0,
                min_data_in_bin=1,
                feature_pre_filter=False,
            ).fit(X[S], y[S])
            T[S] += np.asarray(
                E.BoostInW1()
                .fit(mod, X[S].astype(np.float32), y[S])
                .get_local_influence(Xe.astype(np.float32), np.full(m, y.max() + 10.0))
            )
            c[S] += 1  # the target lies above all outcomes, and a lower loss means a higher output
        add("BoostIn, leaf weighted", T / np.maximum(c, 1)[:, None])
    return rows


PLACES = {"San Francisco": (37.77, -122.42), "Los Angeles": (34.05, -118.25), "Fresno": (36.75, -119.77)}


def california(n=600, MM=6000, few=10, seed=4):
    """Pulls of 600 districts on the predicted median house values of three cities, measured with 6,000 models and predicted from 10."""
    X, y, name = data.oml(537)
    y = np.log(y.astype(float))
    rng = np.random.default_rng(seed)
    i = rng.permutation(len(X))[:n]
    mu, sd = X[i].mean(0), X[i].std(0)
    g = []
    rest = np.setdiff1d(np.arange(len(X)), i)
    la = X[:, 6]
    lo = X[:, 7]
    for k, (a, b) in PLACES.items():
        d = np.hypot(la[rest] - a, (lo[rest] - b) * 0.8)
        q = rest[np.argsort(d)[:15]]
        g.append(q)
    Z = lambda q: np.clip((X[q] - mu) / sd, -6, 6).astype(float)
    T0 = Z(i)
    Te = np.concatenate([Z(q) for q in g])
    t = (y[i] - y[i].mean()) / y[i].std()
    A = halves(rng, MM, n)
    F = outputs("boosting", T0, t, A, np.r_[T0, Te])
    T = pulls(A.astype(float), F)[:, n:]
    P = M.attribute(T0, t, Te, A[:few], F[:few, :n], F[:few, n:], "boosting", task="regression")
    c = lambda V: np.stack([V[:, 15 * k : 15 * k + 15].mean(1) for k in range(3)], 1)
    a, b = c(T), c(P)
    np.savez_compressed(
        f"{OUT}/california.npz",
        lat=la[i],
        lon=lo[i],
        y=y[i],
        T=a,
        P=b,
        places=np.array(list(PLACES)),
        allat=la[::4],
        allon=lo[::4],
    )


if __name__ == "__main__":
    write("regression", (q for k in ("network", "boosting") for d in TABLES for q in one(d, k)))
    california()
