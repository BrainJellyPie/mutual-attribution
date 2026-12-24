"""Convolutional networks with eight filters of 5 x 5 pixels, 16 filters of 3 x 3 pixels, both with a stride of 2, and one linear output. Many networks are trained at the same time."""

import numpy as np, torch, torch.nn.functional as U

torch.set_num_threads(1)


def fwd(P, a):
    """Outputs of B networks. P: weights, first dimension B; a: images, (B, b, 1, 28, 28) or (b, 1, 28, 28)."""
    W1, b1, W2, b2, W3, b3 = P
    B = W1.shape[0]
    a = a[None].expand(B, *a.shape) if a.dim() == 4 else a
    b = a.shape[1]
    z = U.unfold(a.reshape(B * b, 1, 28, 28), 5, padding=2, stride=2).transpose(1, 2).reshape(B, b * 196, 25)
    h = torch.relu(torch.baddbmm(b1, z, W1)).reshape(B * b, 196, 8).transpose(1, 2).reshape(B * b, 8, 14, 14)
    z = U.unfold(h, 3, padding=1, stride=2).transpose(1, 2).reshape(B, b * 49, 72)
    h = torch.relu(torch.baddbmm(b2, z, W2)).reshape(B, b, 784)
    return torch.baddbmm(b3, h, W3)[:, :, 0]


def init(B, g):
    f = lambda i, o: torch.randn(B, i, o, generator=g) * (2 / i) ** 0.5
    return [
        f(25, 8),
        torch.zeros(B, 1, 8),
        f(72, 16),
        torch.zeros(B, 1, 16),
        f(784, 1) * 0.5**0.5,
        torch.zeros(B, 1, 1),
    ]


def train(X, y, A, Xe, seeds, epochs=40, lr=0.004, wd=1e-3, bs=32, chunk=50, keep=False):
    Xt, E = [torch.tensor(np.asarray(v, np.float32)).reshape(-1, 1, 28, 28) for v in (X, Xe)]
    yt = torch.tensor(np.asarray(y, np.float32))
    out, par = [], []
    for c in range(0, len(A), chunk):
        a = A[c : c + chunk]
        B = len(a)
        k = int(a[0].sum())
        I = torch.tensor(np.stack([np.where(r)[0] for r in a]))
        g = torch.Generator().manual_seed(int(seeds[c]))
        P = [p.requires_grad_() for p in init(B, g)]
        m = [torch.zeros_like(p) for p in P]
        v = [torch.zeros_like(p) for p in P]
        t = 0
        nb = k // bs
        tot = epochs * nb
        for _ in range(epochs):
            o = torch.argsort(torch.rand(B, k, generator=g), 1)
            for s in range(nb):
                j = torch.gather(I, 1, o[:, s * bs : (s + 1) * bs if s < nb - 1 else k])
                L = U.binary_cross_entropy_with_logits(fwd(P, Xt[j]), yt[j], reduction="none").mean(
                    1
                ).sum() + 0.5 * wd * sum((p**2).sum() for p in P[::2])
                G = torch.autograd.grad(L, P)
                t += 1
                r = lr * min(1.0, 2 * (1 - (t - 1) / tot))
                with torch.no_grad():
                    for p, q, u, w in zip(P, G, m, v):
                        u.mul_(0.9).add_(q, alpha=0.1)
                        w.mul_(0.999).addcmul_(q, q, value=0.001)
                        p.sub_(r * (u / (1 - 0.9**t)) / ((w / (1 - 0.999**t)).sqrt() + 1e-8))
        with torch.no_grad():
            out.append(torch.cat([fwd(P, q) for q in E.split(200)], 1).numpy().astype(float))
        if keep:
            par += [[p[i].detach().clone() for p in P] for i in range(B)]
    return np.concatenate(out), (par if keep else None)


def grads(p, X):
    """Gradients of the output with respect to all weights, one row for each image."""
    X = torch.tensor(np.asarray(X, np.float32)).reshape(-1, 1, 28, 28)
    f = lambda q, x: fwd([w[None] for w in q], x[None])[0, 0]
    G = torch.func.vmap(torch.func.grad(f), in_dims=(None, 0))(tuple(p), X)
    return torch.cat([g.reshape(len(X), -1) for g in G], 1).numpy().astype(float)


class Net(torch.nn.Module):
    """One network as a module with two outputs."""

    def __init__(s, p):
        super().__init__()
        s.p = torch.nn.ParameterList([torch.nn.Parameter(w.clone()) for w in p])

    def forward(s, x):
        o = fwd([w[None] for w in s.p], x)[0][:, None]
        return torch.cat([torch.zeros_like(o), o], 1)
