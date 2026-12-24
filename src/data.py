"""Tabular datasets from OpenML."""

import os, re, csv, json, urllib.request, warnings
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
C = "data"
os.makedirs(C, exist_ok=True)

# datasets used only to choose the constants of the method
TUNING = [37, 44, 54, 151, 1067, 1120, 1462, 1489]
# datasets of the main comparison
TEST = [
    3,
    15,
    22,
    23,
    28,
    29,
    31,
    32,
    46,
    50,
    182,
    1049,
    1053,
    1461,
    1464,
    1475,
    1494,
    1497,
    1590,
    4534,
    4538,
    40982,
    40983,
    41027,
]


def get(url):
    return urllib.request.urlopen(url, timeout=120).read()


def arff(txt):
    """Table and column types of an ARFF file."""
    names, types, i = [], [], 0
    lines = txt.splitlines()
    for i, l in enumerate(lines):
        s = l.strip()
        if not s or s[0] == "%":
            continue
        if s.lower().startswith("@attribute"):
            m = re.match(r"@attribute\s+('(?:[^'\\]|\\.)*'|\"[^\"]*\"|\S+)\s+(.*)", s, re.I)
            names.append(m.group(1).strip("'\""))
            types.append(
                "cat"
                if "{" in m.group(2)
                else (
                    "num"
                    if m.group(2).strip().lower().split()[0] in ("numeric", "real", "integer")
                    else "str"
                )
            )
        elif s.lower().startswith("@data"):
            break
    body = [l for l in lines[i + 1 :] if l.strip() and not l.strip().startswith("%")]
    if body[0].strip().startswith("{"):
        raise ValueError("sparse")
    r = csv.reader(body, quotechar="'", skipinitialspace=True, escapechar="\\")
    df = pd.DataFrame([x for x in r if len(x) == len(names)], columns=names).replace({"?": np.nan})
    for n, t in zip(names, types):
        df[n] = (
            pd.to_numeric(df[n], errors="coerce")
            if t == "num"
            else df[n].astype(object).where(df[n].isna(), df[n].astype(str).str.strip())
        )
    return df, dict(zip(names, types))


def oml(did):
    """Inputs after one-hot encoding, target and name of an OpenML dataset."""
    p = os.path.join(C, f"oml_{did}.npz")
    if os.path.exists(p):
        z = np.load(p)
        return z["X"], z["y"], str(z["name"])
    d = json.loads(get(f"https://www.openml.org/api/v1/json/data/{did}"))["data_set_description"]
    df, ty = arff(get(f"https://www.openml.org/data/v1/download/{d['file_id']}").decode("utf-8", "replace"))
    tgt = d["default_target_attribute"].split(",")[0].strip('"')
    drop = []
    for k in ("ignore_attribute", "row_id_attribute"):
        v = d.get(k)
        if v:
            drop += v if isinstance(v, list) else [q.strip('"') for q in v.split(",")]
    y = df[tgt]
    X = df.drop(columns=[tgt] + [c for c in drop if c in df and c != tgt])
    out = []
    for c in X:
        if ty[c] == "num":
            v = X[c].astype(float)
            out.append(v.fillna(v.median()).to_numpy()[:, None])
        else:
            vc = X[c].fillna("NA").astype(str)
            if vc.nunique() <= 25:
                out.append(pd.get_dummies(vc).to_numpy(float))
    X = np.hstack(out)
    ok = y.notna().to_numpy()
    X = X[ok]
    y = y[ok].astype(str).to_numpy()
    X = X[:, X.std(0) > 1e-12]
    np.savez(p, X=X.astype(np.float32), y=y.astype("U"), name=d["name"])
    return X.astype(np.float32), y.astype("U"), d["name"]


def table(did, seed, n, m):
    """n training and m test examples. Class 1 is the most frequent class; inputs are standardized with the training examples and limited to [-6, 6]."""
    X, y, name = oml(did)
    rng = np.random.default_rng(1000 * seed + did)
    i = rng.permutation(len(X))[: n + m]
    if len(i) < n + m:
        raise ValueError(f"{name} has only {len(X)} rows")
    u, c = np.unique(y, return_counts=True)
    t = (y == u[c.argmax()]).astype(int)[i]
    X = X[i].astype(float)
    s = X[:n].std(0)
    keep = s > 1e-9
    X = np.clip((X[:, keep] - X[:n, keep].mean(0)) / s[keep], -6, 6)
    return X[:n], t[:n], X[n:], t[n:], name
