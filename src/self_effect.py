"""Absolute or signed strength in the term for the effect of an example on itself."""

import data, subsets, learners as L, mutual_attribution as M
from comparison import score
from results import write


def one(d, k, N, n=250):
    o = subsets.outputs_on_halves(d, k, N=200, M=200, n=n)
    X, y, Xe, A, F = o["X"], o["y"], o["Xe"], o["A"][:N], o["F"][:N].astype(float)
    q = dict(did=d, kind=k, N=N)
    for name, signed in (("absolute", False), ("signed", True)):
        q[name] = score(o, M.attribute(X, y, Xe, A, F[:, :n], F[:, n:], k, signed=signed), n)
    return q


if __name__ == "__main__":
    write("self_effect", (one(d, k, N) for k in L.KINDS for d in data.TEST for N in (10, 50)))
