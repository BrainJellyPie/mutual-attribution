"""Further measures of the balance for the 120 problems and the nine problems with a more precise measurement."""

import glob, numpy as np
from results import OUT, PULLS, write


def measures(T, D, r, y=None):
    """Correlation between the two directions for pulls, pulls toward the true class and loss reductions; sign and ratio of the loss reductions for the strongest 10% of the pairs."""
    n = len(T)
    i, j = np.where(~np.eye(n, dtype=bool))
    s = np.sign(r) if y is None else 2.0 * y - 1
    S = T * s[None]
    c = lambda M: float(np.corrcoef(M[i, j], M[j, i])[0, 1])
    a, b = D[i, j], D[j, i]
    m = np.maximum(np.abs(a), np.abs(b))
    k = np.argsort(-m)[: len(m) // 10]
    q = np.sign(a[k]) == np.sign(b[k])
    X = D - np.diag(np.diag(D))
    A = (X - X.T) / 2
    g = A.sum(0) / n
    A2 = A - (g[None] - g[:, None])
    Z = (X + X.T) / 2 + A2  # without the additional term of a fixed subset size
    o = dict(
        pulls=c(T),
        toward=c(S),
        loss=c(D),
        same_sign_top=float(q.mean()),
        ratio_top=float(np.median((np.minimum(np.abs(a[k]), np.abs(b[k])) / m[k]) * np.where(q, 1, 0))),
        loss_adjusted=c(Z),
    )
    if y is not None:
        o["majority"] = float(max(y.mean(), 1 - y.mean()))
    return o


def problems(files, group):
    for p in sorted(glob.glob(files)):
        z = np.load(p)
        _, d, k = p[:-4].split("/")[-1].split("_")
        yield dict(
            set=group,
            did=int(d),
            kind=k,
            **measures(z["T"].astype(float), z["D"].astype(float), z["r"].astype(float), z["y"]),
        )


if __name__ == "__main__":
    write(
        "balance", [*problems(f"{PULLS}/pulls_*.npz", "main"), *problems(f"{OUT}/precise_*.npz", "precise")]
    )
