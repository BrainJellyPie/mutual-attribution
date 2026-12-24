"""Nine problems with a more precise measurement: 100 training examples and 60,000 models."""

import numpy as np, data, learners as L, mutual_attribution as M
from influence import pulls, loss_reductions, log_loss, loss_balance
from results import OUT


def measure(did, kind, n=100, MM=60000):
    X, y, _, _, name = data.table(did, 5, n, 0)
    rng = np.random.default_rng(did)
    A = L.halves(rng, MM, y)
    F = np.concatenate([L.outputs(kind, X, y, A[i : i + 2000], X, seed0=i) for i in range(0, MM, 2000)])
    lo = log_loss(kind, F, y)
    T = pulls(A.astype(float), F)
    D = loss_reductions(A, lo)
    h = MM // 2
    q = loss_balance(D, loss_reductions(A[:h], lo[:h]), loss_reductions(A[h:], lo[h:]))
    r = M.strengths(y, L.prob(kind, F), A, floor=0.0)
    np.savez_compressed(
        f"{OUT}/precise_{did}_{kind}.npz",
        T=T.astype(np.float32),
        D=D.astype(np.float32),
        r=r,
        y=y,
        name=name,
        **q,
    )


if __name__ == "__main__":
    [measure(d, k) for d in (31, 1494, 29) for k in ("logistic", "svm", "network")]
