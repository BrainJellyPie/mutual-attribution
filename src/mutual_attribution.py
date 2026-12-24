"""Mutual attribution.

The pull of training example i on the output at point j is the strength of i multiplied by a symmetric affinity of i and j.
The weights of the affinity are estimated from the outputs of the trained models at all pairs of training examples.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import nnls, minimize
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import learners as L


def strengths(y, P, A, floor=0.02, training=0.0):
    """Signed held-out error of every training example. training=1 gives the training error instead."""
    A = A.astype(float)
    B = 1.0 - A
    B = np.where(B.sum(0) > 0, B, 1.0)
    e = (1 - training) * (B * (y - P)).sum(0) / np.maximum(B.sum(0), 1) + training * (A * (y - P)).sum(
        0
    ) / np.maximum(A.sum(0), 1)
    return np.sign(e) * (np.abs(e) + floor)


def base_affinities(X, y, Xe, f, fe, trees=100, seed=1):
    """The nine base affinities between all points, from the inputs, the labels and the mean outputs."""
    n = len(X)
    XX = np.r_[X, Xe]
    DD = cdist(XX, XX)
    med = np.median(DD[:n, :n])
    K = {"constant": np.ones((len(XX),) * 2)}
    for h in (0.15, 0.3, 0.6, 1.2):
        K[f"gaussian {h}"] = np.exp(-0.5 * (DD / (h * med)) ** 2)
    R = (RandomForestClassifier if len(np.unique(y)) == 2 else RandomForestRegressor)(
        trees, min_samples_leaf=3, random_state=seed, n_jobs=1
    ).fit(X, y)
    a = R.apply(XX)
    O = np.zeros_like(DD)
    for t in range(trees):
        u = np.unique(a[:, t], return_inverse=True)[1]
        H = np.zeros((len(XX), u.max() + 1), np.float32)
        H[np.arange(len(XX)), u] = 1
        O += H @ H.T
    K["forest"] = O / trees
    g = np.r_[f, fe]
    s = f.std() + 1e-9
    K["input-output"] = K["gaussian 0.3"] * np.exp(-0.5 * ((g[:, None] - g[None]) / (0.5 * s)) ** 2)
    Z = XX - X.mean(0)
    K["linear"] = (Z @ Z.T + 1) / X.shape[1]
    K["ntk"] = neural_tangent_kernel(XX)
    return K


def neural_tangent_kernel(XX):
    """Neural tangent kernel of a network with one hidden layer of rectified linear units and bias terms."""
    Z = np.c_[XX, np.ones(len(XX))] / np.sqrt(XX.shape[1] + 1)
    S = Z @ Z.T
    d = np.sqrt(np.diag(S))
    D = np.outer(d, d)
    c = np.clip(S / D, -1, 1)
    t = np.arccos(c)
    return S * (np.pi - t) / np.pi + D * (np.sin(t) + (np.pi - t) * c) / np.pi


def screened(G, p, n, q, levels):
    """Screened forms of an affinity matrix, one for each screening level.

    p: mean predicted probability of the training examples, or None for the squared error; q: share of the examples in a training subset.
    """
    G = G / np.mean(np.diag(G)[:n])
    s = np.sqrt(np.maximum(q * (p * (1 - p) if p is not None else np.ones(n)), 1e-6))
    B = G[:, :n] * s[None]
    e, U = np.linalg.eigh(B[:n] * s[:, None])
    BU = B @ U
    o = []
    for l in levels:
        K = G - (BU / (np.maximum(e, 0) + l)) @ BU.T
        o.append(K / np.mean(np.diag(K)[:n]))
    return o


LEVELS = (0.01, 0.1, 1.0)


def candidate_affinities(Ks, p, n, q, levels=LEVELS):
    """The base affinities and their screened forms."""
    o = dict(Ks)
    for k, G in Ks.items():
        if k != "constant":
            o.update({f"{k}, screened {l:g}": K for l, K in zip(levels, screened(G, p, n, q, levels))})
    return o


def contrasts(N):
    """N - 1 orthonormal contrasts between N models."""
    return np.linalg.qr(np.c_[np.ones(N), np.eye(N)[:, 1:]])[0][:, 1:].T


def shared_weights(At, r, Yt, Ks, extra=(), signed=False, details=False):
    """Nonnegative weights of the candidate affinities. signed: the term for the effect of an example on itself uses the signed strength."""
    n = At.shape[1]
    Lt = [r[:, None] * k[:n, :n] for k in Ks] + [p[:, :n] for p in extra]
    Z = np.stack(
        [(At @ l - At * np.diag(l)[None]).ravel() for l in Lt]
        + [(At * (r if signed else np.abs(r))[None]).ravel()],
        1,
    )
    s = np.sqrt((Z * Z).mean(0)) + 1e-12
    Z = Z / s
    w, _ = nnls(Z.T @ Z + 1e-6 * len(Z) * np.eye(Z.shape[1]), Z.T @ Yt.ravel())
    return w / s if details else (w / s)[:-1]


def attribute(
    X,
    y,
    Xe,
    A,
    F,
    Fe,
    kind,
    Ks=None,
    extra=(),
    r=None,
    shared=True,
    symmetric=False,
    base=None,
    details=False,
    signed=False,
    task="class",
):
    """Predicted pulls of the training examples (rows) on the new points (columns).

    X, y: inputs and labels of the training examples; Xe: inputs of the new points; A: indicator matrix of the training subsets, models x examples;
    F, Fe: outputs of the models at the training examples and at the new points; kind: learning algorithm; task: 'class' or 'regression'.
    Ks: candidate affinities; base: unscreened affinities for the covariance of the residual part; extra: additional scores with a weight of their own; r: strengths;
    shared=False omits the shared affinity; symmetric=True uses one symmetric matrix of residual affinities; details=True also returns intermediate results.
    """
    A = A.astype(float)
    f, fe = F.mean(0), Fe.mean(0)
    H = contrasts(len(A))
    At, Yt, Ye = H @ A, H @ F, H @ Fe
    N, n = At.shape
    J = n + Fe.shape[1]
    q = np.maximum((At**2).sum(0), 1e-9)
    P = L.prob(kind, F) if task == "class" else F
    if r is None:
        r = strengths(y, P, A)
    if Ks is None:
        base = base_affinities(X, y, Xe, f, fe)
        Ks = candidate_affinities(base, P.mean(0) if task == "class" else None, n, A.mean())
    names = list(Ks)
    K_ = [Ks[k] for k in names]
    w = shared_weights(At, r, Yt, K_, extra, signed)
    Kd = K_ if base is None else list(base.values())
    own = lambda M: M - At * ((At * M).sum(0) / q)[None]
    B0 = r[:, None] * sum(a * k[:n] for a, k in zip(w, K_)) + sum(
        (a * p for a, p in zip(w[len(K_) :], extra)), np.zeros((n, J))
    )
    inf = dict(r=r, w=dict(zip(names + [f"score {i}" for i in range(len(extra))], w)), shared=B0)
    a = float(shared)
    G = At @ B0
    G[:, :n] = own(G[:, :n] - At * np.diag(B0[:, :n])[None])
    Y = np.c_[own(Yt), Ye] - a * G
    # residual part: Gaussian process over the training examples, with the covariance weights that maximize the marginal likelihood
    RA = At * r[None]
    Qs = [RA @ RA.T] + [RA @ k[:n, :n] @ RA.T for k in Kd]
    W = Y @ Y.T / J
    v = np.trace(W) / N

    def nll(t):
        e = np.exp(t)
        V = sum(a * Q for a, Q in zip(e[:-1], Qs))
        V = V + (e[-1] + 1e-6 * v + 1e-7 * np.trace(V) / N) * np.eye(N)
        try:
            c = cho_factor(V, lower=True)
        except np.linalg.LinAlgError:
            return 1e12, np.zeros(len(t))
        Vi = cho_solve(c, np.eye(N))
        H = 0.5 * (Vi - Vi @ W @ Vi)
        return (
            0.5 * (Vi * W).sum() + np.log(np.diag(c[0])).sum(),
            np.r_[[a * (H * Q).sum() for a, Q in zip(e[:-1], Qs)], e[-1] * np.trace(H)],
        )

    t0 = np.r_[[np.log(0.12 * v / max(np.trace(Q) / N, 1e-9)) for Q in Qs], np.log(0.3 * v)]
    e = np.exp(
        minimize(
            nll,
            t0,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=60),
            bounds=[(a - 9, a + 5) for a in t0],
        ).x
    )
    C = e[0] * np.eye(J) + sum(a * k for a, k in zip(e[1:-1], Kd))
    V = RA @ C[:n, :n] @ RA.T
    s = e[-1] + 1e-6 * Y.var() + 1e-7 * np.trace(V) / N
    V = V + s * np.eye(N)
    Vi = np.linalg.inv(V)
    Z = Vi @ Y
    D0 = C[:n, :n] @ (RA.T @ Z)
    # residual coefficient: every contrast is predicted from the other contrasts
    u = Y - Z / np.diag(Vi)[:, None]
    c = float(np.clip((u * Y).sum() / max((u * u).sum(), 1e-12), 0, 1))
    inf["share"] = c
    if symmetric:
        D = C + 1e-2 * np.mean(np.diag(C)) * np.eye(J)
        l, U = np.linalg.eigh(D)
        l = np.maximum(l, 1e-12)
        hl = np.sqrt(l)
        H = (RA @ U[:n]) * hl
        Yw = (Y @ U) / hl
        g, Q = np.linalg.eigh(H @ H.T)
        g = np.maximum(g, 0)
        keep = g > 1e-10 * g.max()
        g, Q = g[keep], Q[:, keep]
        Vh = (H.T @ Q) / np.sqrt(g)
        M = np.sqrt(g)[:, None] * (Q.T @ Yw)
        b = M @ Vh
        S = (b + b.T) / (g[:, None] + g[None] + s)
        O_ = (M - b @ Vh.T) / (g[:, None] + s)
        B = Vh @ (S @ Vh.T + O_)
        B = B + (Vh @ O_).T
        T = a * B0 + r[:, None] * ((U[:n] * hl) @ B @ (U * hl).T)
    else:
        T = a * B0 + c * r[:, None] * D0
    inf["pulls"] = T
    return (T[:, n:], inf) if details else T[:, n:]


def lds(T, A, F):
    """Linear datamodeling score: rank correlation between predicted and actual outputs over held-out subsets, averaged over the test points."""
    from scipy.stats import rankdata

    P = rankdata(A.astype(float) @ T, axis=0)
    Q = rankdata(F, axis=0)
    P = P - P.mean(0)
    Q = Q - Q.mean(0)
    d = np.sqrt((P**2).sum(0) * (Q**2).sum(0))
    return float(np.mean(np.where(d > 0, (P * Q).sum(0) / np.maximum(d, 1e-12), 0)))
