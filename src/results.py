"""Folders, and reading and writing of the numerical results as JSON lines. All folders are relative to the current folder."""

import json, os

OUT = "results"
PULLS = "pulls"
CACHE = "cache"
for folder in (OUT, PULLS, CACHE):
    os.makedirs(folder, exist_ok=True)


def write(name, rows):
    with open(f"{OUT}/{name}.jsonl", "w") as f:
        for q in rows:
            f.write(json.dumps(q) + "\n")
            f.flush()


def read(name):
    with open(f"{OUT}/{name}.jsonl") as f:
        return [json.loads(l) for l in f]
