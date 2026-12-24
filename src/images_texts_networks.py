"""Images, texts and 10 types of neural network."""

import os, io, csv, zipfile, gzip, numpy as np, pandas as pd, data, subsets, learners as L, mutual_attribution as M, internal_information as I, competing_methods as V, convolutional
from comparison import TRAK
from results import OUT, CACHE, write

C = data.C
IMAGES = {
    "chest X-rays": "pneumonia",
    "handwritten digits": "mnist",
    "garments": "fashion",
    "vehicles": "cifar",
}
TEXTS = {"news": "ag", "text messages": "sms", "film reviews": "rt"}


def fetch(name, url):
    """Path of a public file, downloaded at the first use."""
    p = f"{C}/{name}"
    if not os.path.exists(p):
        open(p, "wb").write(data.get(url))
    return p


def images(key, n, m, seed=1):
    """Training and test images of two classes, 28 x 28 pixels."""
    G = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
    if key == "pneumonia":
        z = np.load(fetch("pneumonia.npz", "https://zenodo.org/records/10519652/files/pneumoniamnist.npz"))
        X, y = z["train_images"], z["train_labels"].ravel()
        names = ("normal", "pneumonia")
    elif key == "mnist":
        z = np.load(fetch("mnist.npz", G + "mnist.npz"))
        X, y = z["x_train"], z["y_train"]
        k = np.isin(y, (4, 9))
        X, y = X[k], (y[k] == 9).astype(int)
        names = ("four", "nine")
    elif key == "fashion":
        r = lambda f, o: np.frombuffer(gzip.open(fetch("fa_" + f, G + f)).read(), np.uint8, offset=o)
        X, y = r("train-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28), r("train-labels-idx1-ubyte.gz", 8)
        k = np.isin(y, (0, 6))
        X, y = X[k], (y[k] == 6).astype(int)
        names = ("T-shirt", "shirt")
    else:
        from PIL import Image

        d = pd.read_parquet(
            fetch(
                "cifar.parquet",
                "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet",
            )
        )
        y = d.label.to_numpy()
        k = np.where(np.isin(y, (1, 9)))[0]
        X = np.stack(
            [np.asarray(Image.open(io.BytesIO(d.img[i]["bytes"])).convert("L"))[2:30, 2:30] for i in k]
        )
        y = (y[k] == 9).astype(int)
        names = ("car", "truck")
    X = X.reshape(len(X), 784).astype(float) / 255
    rng = np.random.default_rng(seed)
    a, b = [rng.permutation(np.where(y == c)[0])[: (n + m) // 2] for c in (0, 1)]
    i = rng.permutation(np.r_[a, b])
    X, y = X[i], y[i]
    X = (X - X[:n].mean()) / X[:n].std()
    return X[:n], y[:n], X[n:], y[n:], names


def texts(key, n, m, seed=1):
    """Training and test texts of two classes, as 100 features and as text."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD

    if key == "ag":
        d = list(
            csv.reader(
                open(
                    fetch(
                        "ag.csv",
                        "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv",
                    ),
                    encoding="utf-8",
                )
            )
        )
        D = [(a[1] + ". " + a[2], int(a[0]) - 3) for a in d if a[0] in "34"]
        names = ("business", "science")
    elif key == "sms":
        z = zipfile.ZipFile(
            fetch("sms.zip", "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip")
        )
        D = [
            (l.split("\t", 1)[1], int(l.startswith("spam")))
            for l in z.read("SMSSpamCollection").decode("utf-8").splitlines()
            if "\t" in l
        ]
        names = ("personal", "spam")
    else:
        d = pd.read_parquet(
            fetch(
                "rt.parquet",
                "https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes/resolve/main/train.parquet",
            )
        )
        D = list(zip(d.text, d.label))
        names = ("negative", "positive")
    y = np.array([b for _, b in D])
    rng = np.random.default_rng(seed)
    a, b = [rng.permutation(np.where(y == c)[0])[: (n + m) // 2] for c in (0, 1)]
    i = rng.permutation(np.r_[a, b])
    T = [D[j][0] for j in i]
    Z = TfidfVectorizer(min_df=3, sublinear_tf=True, stop_words="english" if key != "sms" else None).fit(
        [t for t, _ in D]
    )
    X = TruncatedSVD(100, random_state=0).fit(Z.transform([t for t, _ in D])).transform(Z.transform(T))
    X = X / X[:n].std(0).mean()
    y = y[i]
    return X[:n], y[:n], X[n:], y[n:], names, T


def evaluate(X, y, Xe, A, F, Av, Fv, tag, rows, internal=None, N=50, few=10):
    """LDS of mutual attribution, the methods for closed models and the methods that use internal information."""
    n = len(X)
    S = lambda T: M.lds(T, Av, Fv[:, n:])
    add = lambda m, T, N=N: rows.append(dict(**tag, method=m, N=N, lds=S(T)))
    for q in (few, N):
        add("Mutual", M.attribute(X, y, Xe, A[:q], F[:q, :n], F[:q, n:], "network"), q)
    O = V.closed_model_methods(X, y, Xe, A[:N], F[:N, :n], F[:N, n:])
    [add(m, T) for m, T in O.items()]
    if internal:
        [add(m, T) for m, T in internal(A[:N]).items()]


def run_images(name, n=500, m=150, N=100, MM=200):
    X, y, Xe, ye, nm = images(IMAGES[name], n, m)
    p = f"{CACHE}/img_{IMAGES[name]}.npz"
    rng = np.random.default_rng(11)
    A = L.halves(rng, N + MM, y)
    XX = np.r_[X, Xe]
    if not os.path.exists(p):
        F, P = convolutional.train(X, y, A[:N], XX, np.arange(N), keep=True)
        G = np.mean(
            [convolutional.train(X, y, A[N:], XX, 1000 * (r + 1) + np.arange(MM))[0] for r in range(2)], 0
        )
        np.savez(p, F=F, Fv=G, **{f"p{i}": np.stack([q[i].numpy() for q in P[:50]]) for i in range(6)})
    import torch

    z = np.load(p)
    F, G = z["F"], z["Fv"]
    par = [[torch.tensor(z[f"p{i}"][s]) for i in range(6)] for s in range(50)]

    def internal(Ai):
        P = 0.0
        for a, q, f in zip(Ai, par, F):
            J = convolutional.grads(q, XX)
            S = np.where(a)[0]
            pr = L.sig(f)
            P = P + (y - pr[:n])[:, None] * I.damped(J @ J.T, S, pr[S] * (1 - pr[S]), (1.0,))[0][:n] / len(Ai)
        return {
            "Influence function, 50 models": P[:, n:],
            "TRAK": V.trak_module(
                X.reshape(-1, 1, 28, 28),
                y,
                Xe.reshape(-1, 1, 28, 28),
                convolutional.Net(par[0]),
                [convolutional.Net(q).state_dict() for q in par],
                *TRAK,
            ),
        }

    rows = []
    evaluate(
        X,
        y,
        Xe,
        A[:N],
        F,
        A[N:],
        G,
        dict(group="image", data=name, acc=float(((G[:, n:].mean(0) > 0) == ye).mean())),
        rows,
        internal,
    )
    T, i = M.attribute(X, y, Xe, A[:N], F[:, :n], F[:, n:], "network", details=True)
    np.savez_compressed(
        f"{OUT}/images_{IMAGES[name]}.npz",
        X=X.astype(np.float32),
        y=y,
        Xe=Xe.astype(np.float32),
        ye=ye,
        T=i["pulls"].astype(np.float32),
        r=i["r"],
        f=F.mean(0).astype(np.float32),
        names=nm,
    )
    return rows


def network_methods(X, y, Xe, A0, **kw):
    """Influence function and TRAK for fully connected networks."""
    n = len(X)

    def internal(Ai):
        _, mod = I.trained_models("network", X, y, A0, Xe, len(Ai), **kw)
        P = I.internal_affinities("network", X, y, Ai, Xe, mod, lams=(1.0,))[0]
        return {
            "Influence function, 50 models": P[0][:, n:],
            "TRAK": (
                V.trak_library(X, y, Xe, mod, *TRAK)
                if sum(w.size for w in mod[0]["W"]) < 6000 and mod[0]["act"] == "relu"
                else V.trak_dual(X, y, Xe, mod)
            ),
        }

    return internal


def run_texts(name, n=500, m=150, N=200, MM=200):
    X, y, Xe, ye, nm, T = texts(TEXTS[name], n, m)
    rng = np.random.default_rng(11)
    A = L.halves(rng, N + MM, y)
    XX = np.r_[X, Xe]
    F = L.outputs("network", X, y, A[:N], XX)
    G = np.mean([L.outputs("network", X, y, A[N:], XX, seed0=1000 * (r + 1)) for r in range(5)], 0)
    rows = []
    evaluate(
        X,
        y,
        Xe,
        A[:N],
        F,
        A[N:],
        G,
        dict(group="text", data=name, acc=float(((G[:, n:].mean(0) > 0) == ye).mean())),
        rows,
        network_methods(X, y, Xe, A),
    )
    return rows


TYPES = {
    "two hidden layers": dict(hidden=(32, 32)),
    "three hidden layers": dict(hidden=(32, 32, 32)),
    "wide": dict(hidden=(256,)),
    "smooth units": dict(act="tanh"),
    "gradient descent": dict(opt="sgd"),
    "short training": dict(epochs=10),
    "long training": dict(epochs=240),
    "strong decay": dict(wd=0.01),
}
SET = [15, 28, 31, 182, 1053, 1475, 1590, 41027]


def run_types(name, d, n=250, m=150):
    kw = TYPES[name]
    X, y, Xe, ye, nm = data.table(d, 1, n, m)
    rng = np.random.default_rng(7919 + d)
    A = L.halves(rng, 400, y)
    XX = np.r_[X, Xe]
    F = L.outputs("network", X, y, A[:200], XX, **kw)
    G = np.mean([L.outputs("network", X, y, A[200:], XX, seed0=1000 * (r + 1), **kw) for r in range(3)], 0)
    rows = []
    evaluate(
        X,
        y,
        Xe,
        A[:200],
        F,
        A[200:],
        G,
        dict(group=name, data=nm, acc=float(((G[:, n:].mean(0) > 0) == ye).mean())),
        rows,
        network_methods(X, y, Xe, A, **kw),
    )
    return rows


def run_share(share, d, n=250, m=150):
    """Attributions from random halves, tested on models trained on a larger share of the examples."""
    o = subsets.outputs_on_halves(d, "network", N=200, M=200)
    X, y, Xe = o["X"], o["y"], o["Xe"]
    rng = np.random.default_rng(31 + d)
    Av = L.halves(rng, 200, y, share)
    G = np.mean([L.outputs("network", X, y, Av, np.r_[X, Xe], seed0=1000 * (r + 1)) for r in range(5)], 0)
    rows = []
    evaluate(
        X,
        y,
        Xe,
        o["A"],
        o["F"].astype(float),
        Av,
        G,
        dict(group=f"share {share:g}", data=str(o["name"])),
        rows,
        network_methods(X, y, Xe, o["A"]),
    )
    return rows


def run_matched(share, d, n=250, m=150):
    """All models are trained on a larger share of the examples."""
    X, y, Xe, ye, nm = data.table(d, 1, n, m)
    rng = np.random.default_rng(53 + d)
    A = np.r_[L.halves(rng, 200, y, share), L.halves(rng, 200, y, share)]
    XX = np.r_[X, Xe]
    F = L.outputs("network", X, y, A[:200], XX)
    G = np.mean([L.outputs("network", X, y, A[200:], XX, seed0=1000 * (r + 1)) for r in range(5)], 0)
    rows = []
    evaluate(
        X,
        y,
        Xe,
        A[:200],
        F,
        A[200:],
        G,
        dict(group=f"matched {share:g}", data=nm),
        rows,
        network_methods(X, y, Xe, A),
    )
    return rows


if __name__ == "__main__":
    jobs = (
        [lambda k=k: run_images(k) for k in IMAGES]
        + [lambda k=k: run_texts(k) for k in TEXTS]
        + [lambda k=k, d=d: run_types(k, d) for d in SET for k in TYPES]
        + [lambda f=f, s=s, d=d: f(s, d) for f in (run_share, run_matched) for s in (0.75, 0.9) for d in SET]
    )
    write("images_texts_networks", (q for f in jobs for q in f()))
