"""Balance for images, texts and regression, with 150 training examples in each problem."""

import numpy as np, learners as L, mutual_attribution as M, images_texts_networks as G, regression as R, convolutional
from influence import pulls, loss_reductions, log_loss
from balance import measures
from results import write


def problem(group, key, kind, n=150):
    if group == "image":
        X, y, *_ = G.images(G.IMAGES[key], n, 10)
        return X, y, lambda A, s: convolutional.train(X, y, A, X, s + np.arange(len(A)))[0]
    if group == "text":
        X, y, *_ = G.texts(G.TEXTS[key], n, 10)
        return X, y, lambda A, s: L.outputs("network", X, y, A, X, seed0=s)
    X, y, *_ = R.table(int(key), 1, n, 0)
    return X, y, lambda A, s: R.outputs(kind, X, y, A, X, s)


def measure(group, key, kind, MM=4000):
    X, y, f = problem(group, key, kind)
    n = len(y)
    rng = np.random.default_rng(271 + sum(map(ord, key)))
    q = group == "quantity"
    A = R.halves(rng, MM, n) if q else L.halves(rng, MM, y)
    F = np.concatenate([f(A[s : s + 400], s) for s in range(0, MM, 400)])
    lo = 0.5 * (y - F) ** 2 if q else log_loss("network", F, y)
    A = A.astype(float)
    r = M.strengths(y, F if q else L.prob("network", F), A, floor=0.0)
    T = pulls(A, F)
    D = loss_reductions(A, lo)
    h = MM // 2
    a, b = loss_reductions(A[:h], lo[:h]), loss_reductions(A[h:], lo[h:])
    i, j = np.where(~np.eye(n, dtype=bool))
    c = float(np.corrcoef(a[i, j], b[i, j])[0, 1])
    return dict(
        group=group,
        data=key,
        kind=kind,
        repeatability=2 * c / (1 + c),
        first_order=float(np.corrcoef(D[i, j], (T * r[None])[i, j])[0, 1]),
        **measures(T, D, r)
    )


if __name__ == "__main__":
    problems = (
        [("text", k, "network") for k in G.TEXTS]
        + [("quantity", str(d), k) for k in ("network", "boosting") for d in R.TABLES]
        + [("image", k, "network") for k in G.IMAGES]
    )
    write("balance_other_data", (measure(*p, MM=2000 if p[0] == "image" else 4000) for p in problems))
