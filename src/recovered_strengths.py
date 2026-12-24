"""Strengths estimated from the measured pulls."""

import glob, numpy as np
from results import PULLS, write

rank = lambda a: np.argsort(np.argsort(a))


def recover(T, s2, size=0.5):
    """Leading solution of the generalized eigenvalue problem. s2: sampling variance of the pulls on each example; size: stabilizing term in units of the median."""
    T = T - np.diag(np.diag(T))
    n = len(T)
    d = (T**2).sum(0) - (n - 1) * s2
    m = np.median(d[d > 0])
    d = np.maximum(d, 0.02 * m) + size * m
    C = T * T.T / np.sqrt(np.outer(d, d))
    r = np.linalg.eigh(C)[1][:, -1] / np.sqrt(d)
    return r


def problem(p):
    z = np.load(p)
    _, d, k = p[:-4].split("/")[-1].split("_")
    return int(d), k, z["T"].astype(float), z["s2"], z["y"], z["r"]


def compare(e, r, y):
    """Common sign from the labels; rank correlation with the absolute held-out errors; share of examples whose sign matches the class."""
    e = e if np.corrcoef(e, 2 * y - 1)[0, 1] > 0 else -e
    return e, float(np.corrcoef(rank(np.abs(e)), rank(np.abs(r)))[0, 1]), float(((e > 0) == (y == 1)).mean())


def one(p):
    d, k, T, s2, y, r = problem(p)
    e, c, s = compare(recover(T, s2), r, y)
    return dict(did=d, kind=k, recovered=c, recovered_sign=s, strengths=np.round(e, 6).tolist())


if __name__ == "__main__":
    write("recovered_strengths", (one(p) for p in sorted(glob.glob(f"{PULLS}/pulls_*.npz"))))
