"""TRAK and the influence function for the language model, from the compressed gradients of all 50 models."""

import numpy as np, images_texts_networks as G, learners as L, mutual_attribution as M, language_model
from results import write


def one(name, N=50, k=2048):
    X, y, Xe, ye, yy, B, A = language_model.problem(name, N=N)
    _, Fv = language_model.outputs(name, N)
    n = len(X)
    K = np.zeros((n, len(yy)))
    C = 0.0
    U = 0.0
    for s in range(N):
        f, P = B.tune(yy, np.where(A[s])[0], s)
        J = language_model.sketch(P, B, range(len(yy)), k)
        H = J[:n].T @ J[:n]
        V = J[:n] @ np.linalg.solve(H + 0.1 * np.trace(H) / k * np.eye(k), J.T)
        r = y - L.sig(f[:n])
        K += V / N
        C = C + r / N
        U = U + r[:, None] * V / N
    return [
        dict(group="language model", data=name, N=N, method=m, lds=M.lds(T[:, n:], A[N:], Fv[:, n:]))
        for m, T in (("TRAK", C[:, None] * K), ("Influence function, 50 models", U))
    ]


if __name__ == "__main__":
    write("language_model_gradients", (q for k in G.TEXTS for q in one(k)))
