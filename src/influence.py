"""Direct measurement of mutual influence. Each learning problem is trained on 4,000 random halves of 150 training examples."""

import numpy as np, data, learners as L, mutual_attribution as M
from results import PULLS, write


def pulls(A, F):
    """Mean output of the models trained with each example minus the mean output of the models trained without it."""
    At = A - A.mean(0)
    return At.T @ (F - F.mean(0)) / np.maximum((At**2).sum(0), 1e-9)[:, None]


def wcorr(a, b, w):
    """Weighted Pearson correlation."""
    w = w / w.sum()
    a = a - (w * a).sum()
    b = b - (w * b).sum()
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))


def ratios(T, r, Ta=None, Tb=None):
    """Correlation between the two directions for the pulls and for the ratios of pull and strength; Ta, Tb: pulls of two separate halves of the models."""
    n = len(r)
    o = ~np.eye(n, dtype=bool)
    i, j = np.where(o)
    W = (r[:, None] * r[None]) ** 2 / (r[:, None] ** 2 + r[None] ** 2)
    K = T / r[:, None]
    a, b, w = K[i, j], K[j, i], W[i, j]
    q = dict(pulls=float(np.corrcoef(T[i, j], T[j, i])[0, 1]), ratios=wcorr(a, b, w))
    if Ta is not None:
        h = wcorr((Ta / r[:, None])[i, j], (Tb / r[:, None])[i, j], w)
        q["ratios_repeatability"] = 2 * h / (1 + h)
    return q


def log_loss(kind, F, y):
    """Logarithmic loss of every example in every model."""
    P = (
        (np.asarray(F, float) * 100 + 1) / 102
        if kind == "forest"
        else np.clip(L.prob(kind, F), 1e-4, 1 - 1e-4)
    )
    return -np.log(np.where(y == 1, P, 1 - P))


def loss_reductions(A, loss):
    """Loss reductions D[i, j]: mean loss at j of the models trained without i minus the mean loss of the models trained with i, over the models trained without j."""
    A = A.astype(float)
    O = 1 - A
    a, b = A.T @ O, O.T @ O
    return (O.T @ (O * loss)) / np.maximum(b, 1) - (A.T @ (O * loss)) / np.maximum(a, 1)


def loss_balance(D, Da, Db):
    """Correlation between the two directions of the loss reductions, and its repeatability from two separate halves of the models."""
    n = len(D)
    i, j = np.where(~np.eye(n, dtype=bool))
    h = float(np.corrcoef(Da[i, j], Db[i, j])[0, 1])
    return dict(loss=float(np.corrcoef(D[i, j], D[j, i])[0, 1]), loss_repeatability=2 * h / (1 + h))


def measure(did, kind, seed=1, n=150, MM=4000):
    X, y, _, _, name = data.table(did, seed, n, 0)
    A = L.halves(np.random.default_rng(104729 * seed + did), MM, y)
    F = L.outputs(kind, X, y, A, X, seed0=0, **({"trees": 25} if kind == "forest" else {}))
    A = A.astype(float)
    r = M.strengths(y, L.prob(kind, F), A, floor=0.0)
    r = np.where(np.abs(r) < 1e-4, 1e-4 * (2 * y - 1), r)
    T = pulls(A, F)
    h = MM // 2
    Ta, Tb = pulls(A[:h], F[:h]), pulls(A[h:], F[h:])
    loss = log_loss(kind, F, y)
    D = loss_reductions(A, loss)
    q = dict(
        did=did,
        kind=kind,
        data=name,
        **ratios(T, r, Ta, Tb),
        **loss_balance(D, loss_reductions(A[:h], loss[:h]), loss_reductions(A[h:], loss[h:])),
    )
    g = np.random.default_rng(0)
    s = r.copy()
    for c in (0, 1):
        i = np.where(y == c)[0]
        s[i] = r[g.permutation(i)]
    q["ratios_permuted"] = ratios(T, s)["ratios"]
    T, D, Ta, Tb = [np.float32(v) for v in (T, D, Ta, Tb)]
    np.savez_compressed(
        f"{PULLS}/pulls_{did}_{kind}.npz", T=T, D=D, r=r, y=y, s2=((Ta.astype(float) - Tb) ** 2).mean(0) / 4
    )
    return q


if __name__ == "__main__":
    write("influence", (measure(d, k) for k in L.KINDS for d in data.TEST))
