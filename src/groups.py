"""Balance between groups of examples: reduction of the total loss on the held-out records of one group by the training records of another."""

import os, itertools, numpy as np, data, learners as L
from influence import log_loss
from results import write


def clusters(did, seed, G=6, n=600):
    """Records of a dataset, divided into G groups with k-means on the inputs."""
    from sklearn.cluster import KMeans

    X, y, _, _, name = data.table(did, seed, min(n, len(data.oml(did)[0])), 0)
    g = KMeans(G, n_init=3, random_state=seed).fit_predict(X)
    return X, y, g, name


def heart_disease():
    """Heart disease records of the UCI repository in four groups: Cleveland, Budapest, Zurich and Basel, Long Beach."""
    import pandas as pd

    T = []
    for h, f in enumerate(("cleveland", "hungarian", "switzerland", "va")):
        p = f"{data.C}/heart_{f}.csv"
        if not os.path.exists(p):
            open(p, "wb").write(
                data.get(
                    f"https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.{f}.data"
                )
            )
        d = pd.read_csv(p, header=None, na_values=["?", "-9", "-9.0"])
        d["h"] = h
        T.append(d)
    D = pd.concat(T, ignore_index=True)
    y = (D[13] > 0).astype(int).to_numpy()
    g = D.h.to_numpy()
    D.loc[D[4] == 0, 4] = np.nan
    Z = []  # missing cholesterol values are coded as zero
    for c in range(13):
        v = D[c].astype(float)
        if c in (2, 6, 10, 12):
            Z += [(v == u).to_numpy(float) for u in sorted(v.dropna().unique())]
        else:
            Z.append(((v - v.median()) / (v.std() + 1e-9)).fillna(0).to_numpy())
        if v.isna().mean() > 0.05:
            Z.append(v.isna().to_numpy(float))
    return np.clip(np.stack(Z, 1), -6, 6), y, g, "heart disease"


def benefits(X, y, g, kind, splits, seed=0):
    """U[a, b]: benefit that group a gives to group b, averaged over the combinations of the other groups and over random divisions of the records. V: the same with the training records of b always included."""
    G = g.max() + 1
    U = np.zeros((splits, G, G))
    V = U.copy()
    C = np.array(list(itertools.product((0, 1), repeat=G)), bool)
    for s in range(splits):
        rng = np.random.default_rng(1000 * seed + s)
        tr = np.zeros(len(y), bool)
        for a in range(G):
            i = rng.permutation(np.where(g == a)[0])
            tr[i[: len(i) // 2]] = True
        A = C[:, g] & tr[None]
        loss = np.full((len(C), G), np.nan)
        ok = np.array([0 < y[a].sum() < a.sum() for a in A])
        base = np.log(2)
        F = fit(kind, X, y, A[ok], seed0=100 * s)
        l = log_loss(kind, F, y)
        L_ = np.zeros((len(C), len(y)))
        L_[ok] = l
        L_[~ok] = base
        te = ~tr
        for b in range(G):
            loss[:, b] = L_[:, te & (g == b)].sum(1)
        idx = {tuple(c): i for i, c in enumerate(C)}
        for a in range(G):
            for b in range(G):
                if a == b:
                    continue
                w = [c for c in C if not c[a] and not c[b]]
                f = lambda c, on: loss[idx[tuple(np.where(np.isin(np.arange(G), on), True, c))], b]
                U[s, a, b] = np.mean([f(c, []) - f(c, [a]) for c in w if c.any()] or [0])
                V[s, a, b] = np.mean([f(c, [b]) - f(c, [a, b]) for c in w])
    return U, V


def fit(kind, X, y, A, seed0):
    """Outputs of one model for each training set."""
    F = np.empty((len(A), len(X)))
    for i, a in enumerate(A):
        F[i] = L.outputs(kind, X, y, a[None], X, seed0=seed0 + i)[0]
    return F


def balance(U):
    """Correlation between the two directions over all pairs of groups."""
    i, j = np.where(~np.eye(len(U), dtype=bool))
    return float(np.corrcoef(U[i, j], U[j, i])[0, 1])


def one(d, k):
    X, y, g, name = heart_disease() if d == 0 else clusters(d, 1)
    U, V = benefits(X, y, g, k, splits=20 if d == 0 else 6)
    return dict(
        did=d,
        data=name,
        kind=k,
        size=np.bincount(g).tolist(),
        balance=balance(U.mean(0)),
        balance_included=balance(V.mean(0)),
    )


if __name__ == "__main__":
    write("groups", (one(d, k) for k in ("logistic", "svm", "network", "boosting") for d in [0] + data.TEST))
