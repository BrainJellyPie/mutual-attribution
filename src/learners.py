"""The learning algorithms. Every function trains one model on each subset of the training examples and returns the outputs at all points."""

import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np, warnings

warnings.filterwarnings("ignore")
import torch

torch.set_num_threads(1)
KINDS = ("logistic", "svm", "network", "boosting", "forest")
RANDOM = ("network", "forest")  # training depends on a random seed


def halves(rng, N, y, frac=0.5):
    """N random subsets with a given share of the examples and at least two examples of each class."""
    n = len(y)
    A = np.zeros((N, n), bool)
    k = int(round(frac * n))
    for s in range(N):
        while True:
            S = rng.permutation(n)[:k]
            c = y[S].sum()
            if 1 < c < k - 1:
                break
        A[s, S] = True
    return A


sig = lambda f: 1 / (1 + np.exp(-np.clip(f, -30, 30)))


def lo(p, e=1e-3):
    p = np.clip(p, e, 1 - e)
    return np.log(p / (1 - p))


def logistic(X, y, A, Xe, l2=1.0, it=12, keep=False):
    """Logistic regression with a ridge penalty, Newton steps."""
    J = np.c_[X, np.ones(len(X))]
    Je = np.c_[Xe, np.ones(len(Xe))]
    d = J.shape[1]
    P = l2 * np.eye(d)
    P[-1, -1] = 1e-4 * l2
    out = []
    W = []
    for a in np.array_split(A, max(1, len(A) // 100)):
        w = np.zeros((len(a), d))
        a = a.astype(float)
        for _ in range(it):
            p = sig(w @ J.T)
            h = a * np.maximum(p * (1 - p), 1e-6)
            H = (h[:, :, None] * J[None]).transpose(0, 2, 1) @ J + P
            g = (a * (y - p)) @ J - w @ P
            st = np.linalg.solve(H, g[:, :, None])[:, :, 0]
            q = np.abs(st).max(1, keepdims=True)
            w = w + st * np.minimum(1, 3 / np.maximum(q, 1e-9))
        out.append(w @ Je.T)
        W.append(w)
    return np.concatenate(out), ([dict(w=w) for w in np.concatenate(W)] if keep else None)


def svm(X, y, A, Xe, C=1.0):
    from sklearn.svm import SVC

    g = 1 / X.shape[1]
    return np.stack([SVC(C=C, gamma=g).fit(X[a], y[a]).decision_function(Xe) for a in A])


def network(
    X,
    y,
    A,
    Xe,
    seeds,
    hidden=(32,),
    epochs=60,
    lr=0.01,
    wd=1e-3,
    bs=32,
    act="relu",
    opt="adam",
    keep=False,
    chunk=200,
    loss="log",
):
    """Fully connected networks trained with minibatches, many networks at the same time."""
    out = []
    par = []
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    E = torch.tensor(Xe, dtype=torch.float32)
    f_ = torch.relu if act == "relu" else torch.tanh
    for c in range(0, len(A), chunk):
        a = A[c : c + chunk]
        B = len(a)
        k = int(a[0].sum())
        I = torch.tensor(np.stack([np.where(r)[0] for r in a]))
        g = torch.Generator().manual_seed(int(seeds[c]))
        sz = [X.shape[1], *hidden, 1]
        W = [
            torch.randn(B, i, j, generator=g) * np.sqrt((2.0 if act == "relu" else 1.0) / i)
            for i, j in zip(sz[:-1], sz[1:])
        ]
        b = [torch.zeros(B, 1, j) for j in sz[1:]]
        P = W + b
        m1 = [torch.zeros_like(p) for p in P]
        m2 = [torch.zeros_like(p) for p in P]
        t = 0
        L = len(W)
        nb = max(1, k // bs)
        tot = epochs * nb
        for _ in range(epochs):
            o = torch.argsort(torch.rand(B, k, generator=g), 1)
            for s in range(nb):
                j = torch.gather(I, 1, o[:, s * bs : (s + 1) * bs if s < nb - 1 else k])
                h = [Xt[j]]
                z = []
                for l in range(L):
                    u = torch.baddbmm(b[l].expand(-1, h[-1].shape[1], -1), h[-1], W[l])
                    z.append(u)
                    h.append(f_(u) if l < L - 1 else u)
                q = (torch.sigmoid(h[-1][:, :, 0]) if loss == "log" else h[-1][:, :, 0]) - yt[j]
                D = (q / j.shape[1])[:, :, None]
                gW = [None] * L
                gb = [None] * L
                for l in range(L - 1, -1, -1):
                    gW[l] = torch.bmm(h[l].transpose(1, 2), D) + wd * W[l]
                    gb[l] = D.sum(1, keepdim=True)
                    if l:
                        D = torch.bmm(D, W[l].transpose(1, 2)) * (
                            (z[l - 1] > 0).float() if act == "relu" else 1 - h[l] ** 2
                        )
                t += 1
                r = lr * min(1.0, 2 * (1 - (t - 1) / tot))
                for p, G, u, v in zip(P, gW + gb, m1, m2):
                    if opt == "adam":
                        u.mul_(0.9).add_(G, alpha=0.1)
                        v.mul_(0.999).addcmul_(G, G, value=0.001)
                        p.sub_(r * (u / (1 - 0.9**t)) / ((v / (1 - 0.999**t)).sqrt() + 1e-8))
                    else:
                        u.mul_(0.9).add_(G)
                        p.sub_(10 * r * u)
        x = E[None].expand(B, -1, -1)
        for l in range(L):
            x = torch.baddbmm(b[l].expand(-1, x.shape[1], -1), x, W[l])
            x = f_(x) if l < L - 1 else x
        out.append(x[:, :, 0].numpy().astype(float))
        if keep:
            par += [
                dict(
                    W=[w[i].numpy().astype(float) for w in W],
                    b=[v[i, 0].numpy().astype(float) for v in b],
                    act=act,
                )
                for i in range(B)
            ]
    return np.concatenate(out), (par if keep else None)


LGB = dict(
    objective="binary",
    num_leaves=8,
    min_data_in_leaf=5,
    learning_rate=0.15,
    verbose=-1,
    num_threads=1,
    deterministic=True,
    force_col_wise=True,
    seed=0,
    min_data_in_bin=1,
    feature_pre_filter=False,
)


def boosting(X, y, A, Xe, trees=40, keep=False, params={}):
    import lightgbm as lgb

    out = []
    M = []
    for a in A:
        b = lgb.train({**LGB, **params}, lgb.Dataset(X[a], y[a], free_raw_data=True), trees)
        out.append(b.predict(Xe, raw_score=True))
        M.append(b) if keep else None
    return np.stack(out), (M if keep else None)


def forest(X, y, A, Xe, seeds, trees=100):
    from sklearn.ensemble import RandomForestClassifier

    return np.stack(
        [
            RandomForestClassifier(trees, min_samples_leaf=3, random_state=int(s), n_jobs=1)
            .fit(X[a], y[a])
            .predict_proba(Xe)[:, 1]
            for a, s in zip(A, seeds)
        ]
    )


def outputs(kind, X, y, A, Xe, seed0=0, keep=False, **kw):
    """Outputs at Xe for every subset: log odds, the margin for SVMs, the predicted probability for forests."""
    s = seed0 + np.arange(len(A))
    if kind == "logistic":
        o = logistic(X, y, A, Xe, keep=keep, **kw)
    elif kind == "svm":
        o = svm(X, y, A, Xe, **kw), None
    elif kind == "network":
        o = network(X, y, A, Xe, s, keep=keep, **kw)
    elif kind == "boosting":
        o = boosting(X, y, A, Xe, keep=keep, **kw)
    elif kind == "forest":
        o = forest(X, y, A, Xe, s, **kw), None
    return o if keep else o[0]


def prob(kind, F):
    """Predicted probability of class 1."""
    return np.clip(F, 0, 1) if kind == "forest" else sig(F * (2 if kind == "svm" else 1))
