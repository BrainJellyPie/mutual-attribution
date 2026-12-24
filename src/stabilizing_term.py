"""Recovered strengths for different sizes of the stabilizing term."""

import glob
from recovered_strengths import recover, problem, compare
from results import PULLS, write


def one(p, size):
    d, k, T, s2, y, r = problem(p)
    _, c, s = compare(recover(T, s2, size), r, y)
    return dict(did=d, kind=k, size=size, rank=c, sign=s)


if __name__ == "__main__":
    write(
        "stabilizing_term",
        (one(p, s) for p in sorted(glob.glob(f"{PULLS}/pulls_*.npz")) for s in (0, 0.25, 0.5, 1, 2)),
    )
