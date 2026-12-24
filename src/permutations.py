"""Permutation of the ratios of pull and strength among pairs of the same two classes, separately for the two directions."""

import glob, numpy as np
from results import PULLS, write


def one(p, repeats=20):
    z = np.load(p)
    _, d, k = p[:-4].split("/")[-1].split("_")
    T, D, y, r = z["T"].astype(float), z["D"].astype(float), z["y"], z["r"].astype(float)
    n = len(y)
    rf = np.sign(r) * (np.abs(r) + 0.02)
    i, j = np.where(~np.eye(n, dtype=bool))
    c = lambda M: float(np.corrcoef(M[i, j], M[j, i])[0, 1])
    P = T * r[None]
    K = T / rf[:, None]
    g = np.random.default_rng(0)
    v = []
    for _ in range(repeats):
        Q = np.zeros((n, n))
        for a in (0, 1):
            for b in (0, 1):
                m = (y[i] == a) & (y[j] == b)
                Q[i[m], j[m]] = g.permutation(K[i[m], j[m]])
        v.append(c(Q * rf[:, None] * r[None]))
    return dict(
        did=int(d),
        kind=k,
        product=c(P),
        loss_and_product=float(np.corrcoef(D[i, j], P[i, j])[0, 1]),
        permuted=float(np.mean(v)),
    )


if __name__ == "__main__":
    write("permutations", (one(p) for p in sorted(glob.glob(f"{PULLS}/pulls_*.npz"))))
