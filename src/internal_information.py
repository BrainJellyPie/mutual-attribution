"""Affinities and scores computed from the internal information of the trained models."""

import numpy as np, learners as L


def trained_models(kind, X, y, A, Xe, n_first, **kw):
    """The first n_first models with their outputs."""
    XX = np.r_[X, Xe]
    if kind == "network":
        m = int(np.ceil(n_first / 200) * 200)
        F, P = L.network(X, y, A[:m], XX, np.arange(m), keep=True, **kw)
        return F[:n_first], P[:n_first]
    if kind in ("logistic", "boosting"):
        return L.outputs(kind, X, y, A[:n_first], XX, keep=True, **kw)
    if kind == "svm":
        from sklearn.svm import SVC

        M = [SVC(C=1.0, gamma=1 / X.shape[1]).fit(X[a], y[a]) for a in A[:n_first]]
    else:
        from sklearn.ensemble import RandomForestClassifier

        M = [
            RandomForestClassifier(100, min_samples_leaf=3, random_state=s, n_jobs=1).fit(X[a], y[a])
            for s, a in enumerate(A[:n_first])
        ]
    return (np.stack([m.decision_function(XX) if kind == "svm" else m.predict_proba(XX)[:, 1] for m in M]), M)


def tangent(par, XX):
    """Output of a network and matrix of the products of its output gradients with respect to all weights."""
    W, b, act = par["W"], par["b"], par["act"]
    h = [XX]
    z = []
    for l in range(len(W)):
        z.append(h[-1] @ W[l] + b[l])
        h.append((np.maximum(z[-1], 0) if act == "relu" else np.tanh(z[-1])) if l < len(W) - 1 else z[-1])
    D = np.ones((len(XX), 1))
    G = np.zeros((len(XX),) * 2)
    for l in range(len(W) - 1, -1, -1):
        G += (h[l] @ h[l].T + 1) * (D @ D.T)
        if l:
            D = (D @ W[l].T) * ((z[l - 1] > 0) if act == "relu" else 1 - h[l] ** 2)
    return h[-1][:, 0], G


def damped(G, S, w, lams):
    """Products of the output gradients under the inverse curvature matrix of the examples in S, for several damping values."""
    s = np.sqrt(np.maximum(w, 1e-6))
    B = G[:, S] * s[None]
    e, U = np.linalg.eigh(B[S] * s[:, None])
    e = np.maximum(e, 0)
    BU = B @ U
    return [(G - (BU / (e + l)) @ BU.T) / l for l in lams]


LAMS = (0.1, 1.0, 10.0, 100.0)


def internal_affinities(kind, X, y, A, Xe, models, lams=LAMS):
    """Pulls (error of the training example in each model multiplied by the affinity in the model) and affinities, both averaged over the models."""
    n = len(X)
    XX = np.r_[X, Xe]
    J = len(XX)
    K, P, G = [], [], None
    N = len(models)

    def add(c, k, g):
        if len(K) <= c:
            K.append(np.zeros((J, J)))
            P.append(np.zeros((n, J)))
        K[c] += k / N
        P[c] += g[:, None] * k[:n] / N

    for a, M in zip(A, models):
        S = np.where(a)[0]
        if kind in ("network", "logistic"):
            if kind == "network":
                f, G = tangent(M, XX)
            else:
                Z = np.c_[XX, np.ones(J)]
                f = Z @ M["w"]
                G = Z @ Z.T
            p = L.sig(f)
            g = y - p[:n]
            c = 0
            for w in (p[S] * (1 - p[S]), np.ones(len(S))):
                for k in damped(G, S, w, lams):
                    add(c, k, g)
                    c += 1
        elif kind == "boosting":
            leaf = M.predict(XX, pred_leaf=True)
            T = leaf.shape[1]
            cur = np.full(J, L.lo(y[S].mean()))
            k1 = np.zeros((J, J))
            k2 = np.zeros((J, J))
            p1 = np.zeros((n, J))
            p2 = np.zeros((n, J))
            V = leaf_values(M)
            for t in range(T):
                l = leaf[:, t]
                p = L.sig(cur)
                H = np.bincount(l[S], (p * (1 - p))[S], minlength=l.max() + 1) + 1e-3
                same = (l[:, None] == l[None]).astype(float)
                q = same / H[l][None]
                g = (y - p[:n])[:, None]
                k1 += q / T
                k2 += same / T
                p1 += g * q[:n] / T
                p2 += g * same[:n] / T
                cur = cur + V[t][l] if t else V[t][l]
            if not K:
                K += [np.zeros((J, J)) for _ in range(2)]
                P += [np.zeros((n, J)) for _ in range(2)]
            for c, (k, q) in enumerate(((k1, p1), (k2, p2))):
                K[c] += k / N
                P[c] += q / N
        elif kind == "svm":
            if G is None:
                G = np.exp(-((XX[:, None] - XX[None]) ** 2).sum(-1) / X.shape[1])
            al = np.zeros(n)
            al[S[M.support_]] = M.dual_coef_[0]
            f = M.decision_function(XX)
            free = S[M.support_[np.abs(M.dual_coef_[0]) < 1 - 1e-6]]
            Gb = G + 0.0
            p = L.sig(2 * f)
            g = y - p[:n]
            if len(free):
                Fm = np.linalg.solve(
                    np.block(
                        [
                            [G[np.ix_(free, free)] + 1e-3 * np.eye(len(free)), np.ones((len(free), 1))],
                            [np.ones((1, len(free))), np.zeros((1, 1))],
                        ]
                    ),
                    np.r_[G[free], np.ones((1, J))],
                )
                Gb = G - np.c_[G[:, free], np.ones(J)] @ Fm
            Gb = 0.5 * (Gb + Gb.T)
            add(0, G, g)
            add(1, Gb, g)
            hin = (2 * y - 1) * ((2 * y - 1) * f[:n] < 1)
            if len(P) < 4:
                P += [np.zeros((n, J)) for _ in range(2)]
            P[2] += al[:, None] * 2 * G[:n] / N
            P[3] += hin[:, None] * Gb[:n] / N
        elif kind == "forest":
            leaf = M.apply(XX)
            T = leaf.shape[1]
            k = np.zeros((J, J))
            for t in range(T):
                u, l = np.unique(leaf[:, t], return_inverse=True)
                c = np.bincount(l[S], minlength=len(u)) + 1.0
                H = np.zeros((J, len(u)), np.float32)
                H[np.arange(J), l] = 1 / np.sqrt(c[l])
                k += H @ H.T / T
            f = M.predict_proba(XX)[:, 1]
            add(0, k, y - f[:n])
    return P, K


def leaf_values(M):
    """Leaf outputs of every tree, indexed by leaf number."""
    o = []
    for t in M.dump_model()["tree_info"]:
        v = {}
        st = [t["tree_structure"]]
        while st:
            q = st.pop()
            if "leaf_value" in q:
                v[q.get("leaf_index", 0)] = q["leaf_value"]
            else:
                st += [q["left_child"], q["right_child"]]
        o.append(np.array([v.get(i, 0.0) for i in range(max(v) + 1)]))
    return o


def scaled(K, n):
    """Affinities with a mean diagonal of 1 over the training examples."""
    return {f"model {i}": k / np.mean(np.diag(k)[:n]) for i, k in enumerate(K)}
