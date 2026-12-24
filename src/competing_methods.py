"""The other attribution methods."""

import sys, numpy as np, warnings

warnings.filterwarnings("ignore")
import learners as L, internal_information
from scipy.spatial.distance import cdist
from sklearn.linear_model import RidgeCV, lasso_path
from sklearn.ensemble import RandomForestClassifier

EXT = "ext"


# ---------------------------------------------------------------- methods for closed models
def closed_model_methods(X, y, Xe, A, F, Fe, seed=0, loss=None):
    """Scores of all methods for closed models except mirrored influence. loss: losses of the models at the training examples."""
    N, n = A.shape
    A = A.astype(float)
    At = A - A.mean(0)
    f, fe = F.mean(0), Fe.mean(0)
    Yt, Ye = F - f, Fe - fe
    D = cdist(X, Xe)
    med = np.median(cdist(X, X))
    s = 2 * y - 1
    O = {}
    O["Data Banzhaf"] = At.T @ Ye / (At**2).sum(0)[:, None]
    al = np.logspace(-1, 4, 16)
    O["Ridge datamodel"] = RidgeCV(alphas=al, alpha_per_target=True).fit(At, Ye).coef_.T
    T = np.empty((n, Ye.shape[1]))
    fo = np.arange(N) % 4
    g = np.geomspace(1, 0.03, 8)
    for j in range(Ye.shape[1]):
        mx = np.abs(At.T @ Ye[:, j]).max() / N
        e = np.zeros(8)
        for k in range(4):
            a = fo != k
            c = lasso_path(At[a], Ye[a, j], alphas=g * mx, max_iter=200, tol=1e-3)[1]
            e += ((At[~a] @ c - Ye[~a, j][:, None]) ** 2).sum(0)
        T[:, j] = lasso_path(At, Ye[:, j], alphas=g * mx, max_iter=200, tol=1e-3)[1][:, e.argmin()]
    O["LASSO datamodel"] = T
    Yb = np.c_[Yt, Ye]
    B = RidgeCV(alphas=al).fit(At, Yb).coef_.T
    a = fo != 0
    Ba = RidgeCV(alphas=al).fit(At[a], Yb[a]).coef_.T
    Va = np.linalg.svd(At[a] @ Ba, full_matrices=False)[2]
    ks = [k for k in (1, 2, 4, 8, 16) if k < N]
    k = ks[int(np.argmin([(((At[~a] @ Ba) @ Va[:k].T @ Va[:k] - Yb[~a]) ** 2).sum() for k in ks]))]
    V = np.linalg.svd(At @ B, full_matrices=False)[2]
    O["Low-rank datamodel"] = (B @ V[:k].T @ V[:k])[:, n:]
    O["Nearest neighbors"] = s[:, None] * np.exp(-0.5 * (D / (0.3 * med)) ** 2)
    O["KNN-Shapley"] = knn_shapley(y, D)
    R = RandomForestClassifier(100, min_samples_leaf=3, random_state=seed, n_jobs=1).fit(X, y)
    a, b = R.apply(X), R.apply(Xe)
    Q = np.zeros((n, len(Xe)))
    for t in range(100):
        Q += a[:, [t]] == b[:, t][None]
    O["Forest proximity"] = s[:, None] * Q / 100
    K = np.exp(-0.5 * (cdist(X, X) / (0.6 * med)) ** 2)
    O["Representer points"] = np.linalg.solve(K + 0.1 * np.eye(n), f - f.mean())[:, None] * np.exp(
        -0.5 * (D / (0.6 * med)) ** 2
    )
    import lightgbm as lgb

    B = RidgeCV(alphas=al, alpha_per_target=True).fit(At, Yb).coef_.T
    XX = np.r_[X, Xe]
    mm = np.r_[f, fe]
    i, j = [q.ravel() for q in np.meshgrid(np.arange(n), np.arange(len(XX)), indexing="ij")]
    if X.shape[1] > 200:
        from sklearn.decomposition import PCA

        q = PCA(30, random_state=0).fit(X)
        X, XX = q.transform(X), q.transform(XX)
    P = np.c_[X[i], XX[j], np.abs(X[i] - XX[j]), np.sqrt(((X[i] - XX[j]) ** 2).sum(1)), y[i], mm[j], f[i]]
    ok = i != j
    lo = -np.log(np.clip(np.where(y == 1, L.sig(F), 1 - L.sig(F)), 1e-3, 1)) if loss is None else loss
    O["Loss covariance"] = -(lo - lo.mean(0)).T @ Ye / N
    O["Amortized attribution"] = (
        lgb.LGBMRegressor(
            n_estimators=150,
            num_leaves=31,
            learning_rate=0.08,
            subsample=0.5,
            subsample_freq=1,
            verbose=-1,
            n_jobs=1,
            random_state=0,
        )
        .fit(P[ok], B[i, j][ok])
        .predict(P)
        .reshape(n, -1)[:, n:]
    )
    return O


def knn_shapley(y, D, k=5):
    """Shapley values of a classifier based on the k nearest neighbors."""
    n, m = D.shape
    o = np.argsort(D, 0)
    g = (y[o] == 1) * 1.0
    s = np.empty((n, m))
    s[-1] = g[-1] / n
    for i in range(n - 2, -1, -1):
        s[i] = s[i + 1] + (g[i] - g[i + 1]) / k * min(k, i + 1) / (i + 1)
    T = np.empty_like(s)
    np.put_along_axis(T, o, s, 0)
    return T


def mirrored(X, y, Xe, kind, w=5, **kw):
    """Mirrored influence: decrease of the loss of each training example after w copies of the test point are added to the training set."""
    n = len(X)
    m = len(Xe)
    Z = np.r_[X, np.repeat(Xe, w, 0)]
    t = np.r_[y, np.ones(m * w, int)]
    ls = lambda F: -np.log(np.clip(np.where(y == 1, L.prob(kind, F), 1 - L.prob(kind, F)), 1e-3, 1))
    A = np.zeros((m, len(Z)), bool)
    A[:, :n] = True
    for j in range(m):
        A[j, n + j * w : n + (j + 1) * w] = True
    b = ls(L.outputs(kind, X, y, np.ones((1, n), bool), X, seed0=5, **kw))[0]
    return (b[None] - ls(L.outputs(kind, Z, t, A, X, seed0=5, **kw))).T


# ---------------------------------------------------------------- methods that use internal information
def trak_library(X, y, Xe, par, lam=0.1, proj=None):
    """TRAK with the published library, for networks with rectified linear units."""
    sys.path.insert(0, f"{EXT}/trak")
    import torch, tempfile, logging
    from trak import TRAKer
    from trak.projectors import NoOpProjector, BasicProjector, ProjectionType
    from torch.utils.data import TensorDataset, DataLoader

    n = len(X)
    H = len(par[0]["W"])

    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.l = torch.nn.ModuleList([torch.nn.Linear(*w.shape) for w in par[0]["W"]])

        def forward(s, x):
            for i, l in enumerate(s.l):
                x = l(x)
                x = torch.relu(x) if i < H - 1 else x
            return torch.cat([torch.zeros_like(x), x], 1)

    ck = [
        {
            **{f"l.{i}.weight": torch.tensor(w.T, dtype=torch.float32) for i, w in enumerate(q["W"])},
            **{f"l.{i}.bias": torch.tensor(b, dtype=torch.float32) for i, b in enumerate(q["b"])},
        }
        for q in par
    ]
    net = Net()
    p = sum(q.numel() for q in net.parameters())
    DL = lambda a, t: DataLoader(
        TensorDataset(torch.tensor(a, dtype=torch.float32), torch.tensor(t, dtype=torch.long)), batch_size=128
    )
    with tempfile.TemporaryDirectory() as td:
        pr = (
            NoOpProjector(grad_dim=p, proj_dim=p, device="cpu")
            if not proj
            else BasicProjector(
                grad_dim=p, proj_dim=proj, seed=0, proj_type=ProjectionType.rademacher, device="cpu"
            )
        )
        k = TRAKer(
            model=net,
            task="image_classification",
            train_set_size=n,
            save_dir=td,
            device="cpu",
            projector=pr,
            proj_dim=proj or p,
            use_half_precision=False,
            lambda_reg=lam,
            logging_level=logging.ERROR,
        )
        for i, c in enumerate(ck):
            k.load_checkpoint(c, model_id=i)
            for b in DL(X, y):
                k.featurize(batch=b, num_samples=len(b[0]))
        k.finalize_features()
        for i, c in enumerate(ck):
            k.start_scoring_checkpoint(exp_name="t", checkpoint=c, model_id=i, num_targets=len(Xe))
            for b in DL(Xe, np.ones(len(Xe), int)):
                k.score(batch=b, num_samples=len(b[0]))
        return np.array(k.finalize_scores(exp_name="t"))


def trak_dual(X, y, Xe, par, lam=0.1):
    """TRAK written with the n x n matrix of gradient products between examples, P (P'P + lam I)^-1 g = (PP' + lam I)^-1 P g."""
    n = len(X)
    s = 2.0 * y - 1
    p = sum(w.size + len(b) for w, b in zip(par[0]["W"], par[0]["b"]))
    T = 0.0
    o = 0.0
    for q in par:
        f, G = internal_information.tangent(q, np.r_[X, Xe])
        G = G / p
        T = T + s[:, None] * np.linalg.solve(G[:n, :n] + lam * np.eye(n), G[:n, n:]) / len(par)
        o = o + (1 - L.sig(s * f[:n])) / len(par)
    return T * o[:, None]


def trak_module(X, y, Xe, net, ck, lam=0.1, proj=None):
    """TRAK with the published library, for any network with two outputs."""
    sys.path.insert(0, f"{EXT}/trak")
    import torch, tempfile, logging
    from trak import TRAKer
    from trak.projectors import NoOpProjector
    from torch.utils.data import TensorDataset, DataLoader

    n = len(X)
    p = sum(q.numel() for q in net.parameters())
    DL = lambda a, t: DataLoader(
        TensorDataset(torch.tensor(a, dtype=torch.float32), torch.tensor(t, dtype=torch.long)), batch_size=64
    )
    with tempfile.TemporaryDirectory() as td:
        k = TRAKer(
            model=net,
            task="image_classification",
            train_set_size=n,
            save_dir=td,
            device="cpu",
            projector=NoOpProjector(grad_dim=p, proj_dim=p, device="cpu"),
            proj_dim=p,
            use_half_precision=False,
            lambda_reg=lam,
            logging_level=logging.ERROR,
        )
        for i, c in enumerate(ck):
            k.load_checkpoint(c, model_id=i)
            for b in DL(X, y):
                k.featurize(batch=b, num_samples=len(b[0]))
        k.finalize_features()
        for i, c in enumerate(ck):
            k.start_scoring_checkpoint(exp_name="t", checkpoint=c, model_id=i, num_targets=len(Xe))
            for b in DL(Xe, np.ones(len(Xe), int)):
                k.score(batch=b, num_samples=len(b[0]))
        return np.array(k.finalize_scores(exp_name="t"))


def tree_library(X, y, Xe, models_A, methods=("BoostIn", "LeafInfluenceSP", "Trex")):
    """BoostIn, LeafInfluence and TREX with the library tree_influence. The scores are averaged over the models that contain an example."""
    sys.path.insert(0, f"{EXT}/tree_influence")
    import lightgbm as lgb
    import tree_influence.explainers as E

    n = len(X)
    m = len(Xe)
    o = np.ones(m, int)
    O = {}
    for nm in methods:
        T = np.zeros((n, m))
        c = np.zeros(n)
        for a in models_A:
            S = np.where(a)[0]
            M = lgb.LGBMClassifier(
                n_estimators=40,
                verbose=-1,
                n_jobs=1,
                num_leaves=8,
                min_child_samples=5,
                learning_rate=0.15,
                deterministic=True,
                force_col_wise=True,
                random_state=0,
                min_data_in_bin=1,
                feature_pre_filter=False,
            ).fit(X[S], y[S])
            T[S] += np.asarray(
                getattr(E, nm)()
                .fit(M, X[S].astype(np.float32), y[S])
                .get_local_influence(Xe.astype(np.float32), o)
            )
            c[S] += 1
        O[nm] = T / np.maximum(c, 1)[:, None]
    return O
