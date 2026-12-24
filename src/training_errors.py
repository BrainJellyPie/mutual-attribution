"""Training errors in place of held-out errors as strengths, and concentration of the strengths."""

import numpy as np, data, subsets, learners as L, mutual_attribution as M
from comparison import score
from results import write


def one(d, k, n=250, N=50):
    o = subsets.outputs_on_halves(d, k, N=200, M=200, n=n)
    X, y, Xe, A, F = o["X"], o["y"], o["Xe"], o["A"][:N], o["F"][:N].astype(float)
    P = L.prob(k, F[:, :n])
    a = (X, y, Xe, A, F[:, :n], F[:, n:], k)
    v = np.sort(np.abs(M.strengths(y, P, A, floor=0.0)))[::-1]
    return dict(
        did=d,
        kind=k,
        held_out=score(o, M.attribute(*a), n),
        training=score(o, M.attribute(*a, r=M.strengths(y, P, A, training=1.0)), n),
        top_40=float(v[:40].sum() / v.sum()),
    )


if __name__ == "__main__":
    write("training_errors", (one(d, k) for k in L.KINDS for d in data.TEST))
