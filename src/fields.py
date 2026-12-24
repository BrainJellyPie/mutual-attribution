"""Pull of one training example as a field over two measurements, measured with 4,000 models and predicted from 10."""

import numpy as np, data, learners as L, mutual_attribution as M
from influence import pulls
from results import OUT


def plane(seed=3, n=150, MM=4000, g=41, lim=2.6, few=10):
    X, y, name = data.oml(37)
    y = (y == "tested_positive").astype(int)
    Z = X[:, [1, 5]].astype(float)
    ok = (Z > 0).all(1)
    Z, y = Z[ok], y[ok]
    mu, sd = Z.mean(0), Z.std(0)
    Z = (
        Z - mu
    ) / sd  # plasma glucose and body mass index of the records without missing values (coded as zero)
    rng = np.random.default_rng(seed)
    i = rng.permutation(len(Z))[:n]
    X, y = Z[i], y[i]
    t = np.linspace(-lim, lim, g)
    G = np.stack(np.meshgrid(t, t), -1).reshape(-1, 2)
    A = L.halves(rng, MM, y)
    XX = np.r_[X, G]
    o = dict(X=X, y=y, t=t, mu=mu, sd=sd)
    for k in L.KINDS:
        F = L.outputs(k, X, y, A, XX, seed0=0)
        T = pulls(A.astype(float), F)
        P, inf = M.attribute(X, y, G, A[:few], F[:few, :n], F[:few, n:], k, details=True)
        r = M.strengths(y, L.prob(k, F[:, :n]), A, floor=0.0)
        o.update(
            {
                f"{k}_T": T.astype(np.float32),
                f"{k}_P": np.c_[inf["pulls"][:, :n], P].astype(np.float32),
                f"{k}_f": F.mean(0).astype(np.float32),
                f"{k}_r": r,
            }
        )
    np.savez_compressed(f"{OUT}/fields.npz", **o)


if __name__ == "__main__":
    plane()
