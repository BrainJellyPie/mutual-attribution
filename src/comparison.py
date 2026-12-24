"""Main comparison: 24 datasets and five learning algorithms, 250 training and 150 test examples, 50 models for the methods that learn from random halves."""

import numpy as np, data, subsets, learners as L, mutual_attribution as M, internal_information as I, competing_methods as V
from influence import log_loss
from results import write

TRAK = (0.1, None)  # damping, no projection
DAMPING = dict(network=2, logistic=1)  # position of the damping of the influence function of a single model


def mutual_attribution(o, k, N, n, variants=True):
    """The method with N models and its variants."""
    X, y, Xe, A, F = o["X"], o["y"], o["Xe"], o["A"][:N], o["F"][:N].astype(float)
    a = (X, y, Xe, A, F[:, :n], F[:, n:])
    P = L.prob(k, F[:, :n])
    R = {}
    Ks = M.base_affinities(X, y, Xe, F[:, :n].mean(0), F[:, n:].mean(0))
    Kl = M.candidate_affinities(Ks, P.mean(0), n, A.mean())
    T, i = M.attribute(*a, k, Ks=Kl, base=Ks, details=True)
    R["Mutual"] = T
    r = i["r"]
    if variants:
        R["shared affinity only"] = i["shared"][:, n:]
        R["residual part only"] = M.attribute(*a, k, Ks=Kl, base=Ks, shared=False)
        R["no screening"] = M.attribute(*a, k, Ks=Ks, base=Ks)
        R["class sign only"] = M.attribute(*a, k, Ks=Kl, base=Ks, r=(2.0 * y - 1) * np.abs(r).mean())
        g = np.random.default_rng(0)
        s = r.copy()
        for c in (0, 1):
            j = np.where(y == c)[0]
            s[j] = r[g.permutation(j)]
        R["permuted strengths"] = M.attribute(*a, k, Ks=Kl, base=Ks, r=s)
        R["constant strength"] = M.attribute(*a, k, Ks=Kl, base=Ks, r=np.ones(n) * np.abs(r).mean())
    return R, (Ks, Kl), i


def score(o, T, n):
    """LDS on the held-out halves."""
    Av, Fv = o["Av"], o["Fv"][:, n:].astype(float)
    return M.lds(T, Av, Fv)


def one(d, k, n=250, N=50):
    o = subsets.outputs_on_halves(d, k, N=200, M=200, n=n)
    X, y, Xe, A, F = o["X"], o["y"], o["Xe"], o["A"][:N], o["F"][:N].astype(float)
    a = (X, y, Xe, A, F[:, :n], F[:, n:])
    rows = []
    R, (Ks, Kl), inf = mutual_attribution(o, k, N, n)
    Av, Fv = o["Av"].astype(float), o["Fv"][:, n:].astype(float)
    pr = F[:, n:].mean(0) + (Av - A.mean(0)) @ R["Mutual"]
    r2 = 1 - ((Fv - pr) ** 2).sum() / ((Fv - Fv.mean(0)) ** 2).sum()
    for q in (10, 20, 200):
        R[f"Mutual, {q} models"] = mutual_attribution(o, k, q, n, False)[0]["Mutual"]
    loss = np.maximum(0, 1 - (2 * y - 1) * F[:, :n]) if k == "svm" else log_loss(k, F[:, :n], y)
    R.update(V.closed_model_methods(*a, loss=loss))
    R["Mirrored influence"] = V.mirrored(X, y, Xe, k)
    mod = I.trained_models(k, X, y, o["A"], Xe, N)[1]
    Pi, Ki = I.internal_affinities(k, X, y, A, Xe, mod)
    ex = [q / np.abs(q[:, :n]).mean() for q in Pi]
    R["Mutual, internal"] = M.attribute(*a, k, Ks={**Kl, **I.scaled(Ki, n)}, extra=ex, base=Ks)
    full = np.ones((1, n), bool)
    if k in ("network", "logistic"):
        R["Influence function, 50 models"] = Pi[1][:, n:]
        m1 = L.outputs(k, X, y, full, np.r_[X, Xe], keep=True)[1]
        R["Influence function"] = I.internal_affinities(k, X, y, full, Xe, m1)[0][DAMPING[k]][:, n:]
    if k == "network":
        R["TRAK"] = V.trak_library(X, y, Xe, mod, *TRAK)
        R["Gradient similarity"] = sum(
            (y - L.sig(f[:n]))[:, None] * G[:n, n:] for f, G in (I.tangent(m, np.r_[X, Xe]) for m in mod)
        )
    if k == "boosting":
        Z = V.tree_library(X, y, Xe, A, ("BoostIn", "BoostInW1", "LeafInfluenceSP", "Trex"))
        R.update(
            {
                "BoostIn": Z["BoostIn"],
                "BoostIn, leaf weighted": Z["BoostInW1"],
                "LeafInfluence": Z["LeafInfluenceSP"],
                "TREX": Z["Trex"],
            }
        )
    if k == "svm":
        R["Dual weights"] = Pi[2][:, n:]
        R["Influence function, 50 models"] = Pi[3][:, n:]
    if k == "forest":
        R["Shared leaves"] = Pi[0][:, n:]
    for m, T in R.items():
        rows.append(dict(did=d, data=str(o["name"]), kind=k, method=m, lds=score(o, T, n)))
    acc = float(((L.prob(k, Fv).mean(0) > 0.5) == o["ye"]).mean())
    rows.append(
        dict(
            did=d,
            data=str(o["name"]),
            kind=k,
            method="summary",
            acc=acc,
            r2=float(r2),
            w={q: float(v) for q, v in inf["w"].items()},
            share=inf["share"],
            pos=float(y.mean()),
            d=X.shape[1],
        )
    )
    return rows


if __name__ == "__main__":
    write("comparison", (q for k in L.KINDS for d in data.TEST for q in one(d, k)))
