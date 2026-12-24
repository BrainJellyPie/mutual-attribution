"""Pretrained language model (BERT with two layers of width 128) fine-tuned on random halves of 300 texts."""

import os, json, re, unicodedata, numpy as np, torch, torch.nn.functional as U, learners as L, images_texts_networks as G
from results import CACHE, write

torch.set_num_threads(1)
HF = "https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/main/"


def pretrained():
    """Weights and vocabulary of the pretrained model."""
    b = open(G.fetch("bert_tiny.safetensors", HF + "model.safetensors"), "rb").read()
    n = int.from_bytes(b[:8], "little")
    h = json.loads(b[8 : 8 + n])
    W = {
        k: torch.tensor(
            np.frombuffer(b, np.float32, count=int(np.prod(v["shape"])), offset=8 + n + v["data_offsets"][0])
            .reshape(v["shape"])
            .copy()
        )
        for k, v in h.items()
        if k != "__metadata__" and v["dtype"] == "F32"
    }
    return W, {
        t: i
        for i, t in enumerate(
            open(G.fetch("bert_tiny_vocab.txt", HF + "vocab.txt"), encoding="utf-8").read().split("\n")
        )
    }


def tokens(t, V, m=64):
    """Token numbers of a lowercase text, at most m."""
    t = "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")
    o = []
    for w in re.findall(r"\w+|[^\w\s]", t):
        i = 0
        s = []
        while i < len(w):
            j = len(w)
            while j > i and ("##" if i else "") + w[i:j] not in V:
                j -= 1
            if j == i:
                s = [V["[UNK]"]]
                break
            s.append(V[("##" if i else "") + w[i:j]])
            i = j
        o += s
    return [V["[CLS]"]] + o[: m - 2] + [V["[SEP]"]]


class Model:
    """The model with a linear output; texts are tokenized once."""

    def __init__(s, texts, m=64):
        W, V = pretrained()
        W = {
            k.replace("gamma", "weight").replace("beta", "bias"): v.float()
            for k, v in W.items()
            if k.startswith("bert.")
        }
        T = [tokens(t, V, m) for t in texts]
        used = sorted({0, *(i for t in T for i in t)})
        ix = {v: i for i, v in enumerate(used)}
        m = max(map(len, T))
        s.ids = torch.zeros(len(T), m, dtype=torch.long)
        s.mask = torch.zeros(len(T), m)
        for i, t in enumerate(T):
            s.ids[i, : len(t)] = torch.tensor([ix[v] for v in t])
            s.mask[i, : len(t)] = 1
        g = lambda k: W["bert." + k].clone()
        s.P0 = dict(
            word=g("embeddings.word_embeddings.weight")[used],
            pos=g("embeddings.position_embeddings.weight")[:m]
            + g("embeddings.token_type_embeddings.weight")[:1],
            ln_w=g("embeddings.LayerNorm.weight"),
            ln_b=g("embeddings.LayerNorm.bias"),
            pw=g("pooler.dense.weight"),
            pb=g("pooler.dense.bias"),
            cw=torch.zeros(1, 128),
            cb=torch.zeros(1),
        )
        for l in range(2):
            for a, b in (
                ("q", "attention.self.query"),
                ("k", "attention.self.key"),
                ("v", "attention.self.value"),
                ("o", "attention.output.dense"),
                ("n1", "attention.output.LayerNorm"),
                ("i", "intermediate.dense"),
                ("f", "output.dense"),
                ("n2", "output.LayerNorm"),
            ):
                s.P0[f"{l}{a}w"] = g(f"encoder.layer.{l}.{b}.weight")
                s.P0[f"{l}{a}b"] = g(f"encoder.layer.{l}.{b}.bias")

    def forward(s, P, i):
        L_ = int(s.mask[i].sum(1).max())
        ids, mk = s.ids[i][:, :L_], s.mask[i][:, :L_]
        B = len(ids)
        h = U.layer_norm(P["word"][ids] + P["pos"][:L_], (128,), P["ln_w"], P["ln_b"], 1e-12)
        bias = ((1 - mk) * -1e9)[:, None, None]
        for l in "01":
            q, k, v = [
                U.linear(h, P[l + a + "w"], P[l + a + "b"]).view(B, L_, 2, 64).transpose(1, 2) for a in "qkv"
            ]
            a = torch.softmax(q @ k.transpose(-1, -2) / 8.0 + bias, -1) @ v
            h = U.layer_norm(
                h + U.linear(a.transpose(1, 2).reshape(B, L_, 128), P[l + "ow"], P[l + "ob"]),
                (128,),
                P[l + "n1w"],
                P[l + "n1b"],
                1e-12,
            )
            h = U.layer_norm(
                h + U.linear(U.gelu(U.linear(h, P[l + "iw"], P[l + "ib"])), P[l + "fw"], P[l + "fb"]),
                (128,),
                P[l + "n2w"],
                P[l + "n2b"],
                1e-12,
            )
        return U.linear(torch.tanh(U.linear(h[:, 0], P["pw"], P["pb"])), P["cw"], P["cb"])[:, 0]

    def tune(s, y, S, seed, epochs=8, lr=5e-4, bs=16):
        g = torch.Generator().manual_seed(int(seed))
        P = {k: v.clone() for k, v in s.P0.items()}
        P["cw"] = torch.randn(1, 128, generator=g) * 0.02
        P = {k: v.requires_grad_() for k, v in P.items()}
        o = torch.optim.AdamW(list(P.values()), lr=lr, weight_decay=0.01)
        S = torch.tensor(S)
        y = torch.tensor(y, dtype=torch.float32)
        nb = len(S) // bs
        tot = epochs * nb
        t = 0
        for _ in range(epochs):
            p = S[torch.randperm(len(S), generator=g)]
            for b in range(nb):
                i = p[b * bs : (b + 1) * bs if b < nb - 1 else len(p)]
                o.param_groups[0]["lr"] = lr * min(1, (t + 1) / 8) * (1 - t / tot)
                o.zero_grad()
                U.binary_cross_entropy_with_logits(s.forward(P, i), y[i]).backward()
                o.step()
                t += 1
        with torch.no_grad():
            f = (
                torch.cat(
                    [s.forward(P, torch.arange(a, min(a + 100, len(y)))) for a in range(0, len(y), 100)]
                )
                .numpy()
                .astype(float)
            )
        return f, {k: v.detach() for k, v in P.items()}


def sketch(P, model, idx, k, seed=0):
    """Gradients of the output with respect to all weights, compressed to k dimensions with a random sign projection."""
    g = np.random.default_rng(seed)
    names = list(P)
    H = [torch.tensor(g.integers(0, k, P[a].numel())) for a in names]
    Q = [torch.tensor(g.choice([-1.0, 1.0], P[a].numel()), dtype=torch.float32) for a in names]
    O = torch.zeros(len(idx), k)
    R = [P[a].requires_grad_() for a in names]
    for r, i in enumerate(idx):
        for h, q, d in zip(H, Q, torch.autograd.grad(model.forward(P, torch.tensor([i])), R)):
            O[r].index_add_(0, h, q * d.reshape(-1))
    return O.numpy().astype(float)


def problem(name, n=300, m=100, N=50, MM=150):
    """Data, model and training subsets."""
    X, y, Xe, ye, _, T = G.texts(G.TEXTS[name], n, m, seed=2)
    return X, y, Xe, ye, np.r_[y, ye], Model(T), L.halves(np.random.default_rng(17), N + MM, y)


def outputs(name, N=50, MM=150, reps=3):
    """Outputs of N models for the methods and mean outputs of reps models for each of MM held-out halves."""
    X, y, Xe, ye, yy, B, A = problem(name, N=N, MM=MM)
    p = f"{CACHE}/language_model_{G.TEXTS[name]}.npz"
    if not os.path.exists(p):
        F = np.stack([B.tune(yy, np.where(a)[0], s)[0] for s, a in enumerate(A)])
        H = [F[N:]] + [
            np.stack([B.tune(yy, np.where(a)[0], 10000 * r + s)[0] for s, a in enumerate(A[N:])])
            for r in range(1, reps)
        ]
        np.savez(p, F=F[:N], Fv=sum(H) / reps)
    z = np.load(p)
    return z["F"], z["Fv"]


def run(name, N=50):
    X, y, Xe, ye, _, _, A = problem(name, N=N)
    n = len(X)
    F, Fv = outputs(name, N)
    acc = float(((Fv[:, n:].mean(0) > 0) == ye).mean())
    rows = []
    G.evaluate(X, y, Xe, A[:N], F, A[N:], Fv, dict(group="language model", data=name, acc=acc), rows, N=N)
    return rows


if __name__ == "__main__":
    write("language_model", (q for k in G.TEXTS for q in run(k)))
