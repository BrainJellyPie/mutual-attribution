"""Numerical examples of Proposition 1, for pairs and for groups, and of Proposition 3."""

import numpy as np
from results import write

rng = np.random.default_rng(0)
n, d = 60, 5
X = rng.normal(size=(n, d))
y = X @ rng.normal(size=d) + rng.normal(size=n)
out = {}
# Proposition 1: Bayesian linear model with a Gaussian process prior, pairs of examples
K = np.exp(-0.5 * ((X[:, None] - X[None]) ** 2).sum(-1) / d) + 0.3 * X @ X.T
s2 = 0.5


def logp(j, S):
    if len(S) == 0:
        m, v = 0.0, K[j, j]
    else:
        A = np.linalg.solve(K[np.ix_(S, S)] + s2 * np.eye(len(S)), np.c_[y[S], K[S, j]])
        m, v = K[j, S] @ A[:, 0], K[j, j] - K[j, S] @ A[:, 1]
    return -0.5 * np.log(2 * np.pi * (v + s2)) - 0.5 * (y[j] - m) ** 2 / (v + s2)


g = []
for _ in range(2000):
    p = rng.permutation(n)
    i, j, S = p[0], p[1], p[2 : 2 + rng.integers(0, 40)]
    g.append((logp(j, np.r_[S, i].astype(int)) - logp(j, S), logp(i, np.r_[S, j].astype(int)) - logp(i, S)))
g = np.array(g)
out["bayes_max_difference"] = float(np.abs(g[:, 0] - g[:, 1]).max())
out["bayes_typical_size"] = float(np.abs(g).mean())
out["bayes_correlation"] = float(np.corrcoef(g.T)[0, 1])


# Proposition 1 for two disjoint groups of examples
def logj(B, S):
    C = K[np.ix_(B, B)] + s2 * np.eye(len(B))
    m = np.zeros(len(B))
    if len(S):
        W = np.linalg.solve(K[np.ix_(S, S)] + s2 * np.eye(len(S)), np.c_[y[S], K[np.ix_(S, B)]])
        m = K[np.ix_(B, S)] @ W[:, 0]
        C = C - K[np.ix_(B, S)] @ W[:, 1:]
    e = y[B] - m
    return -0.5 * np.linalg.slogdet(2 * np.pi * C)[1] - 0.5 * e @ np.linalg.solve(C, e)


h = []
for _ in range(300):
    p = rng.permutation(n)
    a, b = rng.integers(1, 25, 2)
    A, B, S = p[:a], p[a : a + b], p[a + b : a + b + rng.integers(0, 10)]
    h.append((logj(B, np.r_[S, A]) - logj(B, S), logj(A, np.r_[S, B]) - logj(A, S)))
h = np.array(h)
out["bayes_group_max_difference"] = float(np.abs(h[:, 0] - h[:, 1]).max())
out["bayes_group_typical_size"] = float(np.abs(h).mean())
# Proposition 3: ridge regression
l = 2.0
fit = lambda S: np.linalg.solve(X[S].T @ X[S] + l * np.eye(d), X[S].T @ y[S])
f = X @ fit(np.arange(n))
T = np.empty((n, n))
e = np.empty(n)
for i in range(n):
    S = np.delete(np.arange(n), i)
    q = X @ fit(S)
    T[i] = f - q
    e[i] = y[i] - q[i]
R = T / e[:, None]
out["ridge_max_asymmetry"] = float(np.abs(R - R.T).max())
out["ridge_typical_size"] = float(np.abs(R).mean())
out["ridge_raw_correlation"] = float(np.corrcoef(T[np.triu_indices(n, 1)], T.T[np.triu_indices(n, 1)])[0, 1])
write("propositions", [out])
