import sys
import json
import numpy as np
import torch
from data import load
from run import Norm, prepare, train, folds, MAX_QUERY

K = 50
DRAWS = 5


@torch.no_grad()
def own_vs_other(m, data, test, seed):
    rng = np.random.default_rng(2000 + seed)
    out = []
    for s in test:
        x, y = data[s]
        half = len(y) // 2
        qi = np.arange(half, len(y))
        if len(qi) > MAX_QUERY:
            qi = rng.choice(qi, MAX_QUERY, replace=False)
        qx, qy = x[qi][None], y[qi][None]
        others = [o for o in test if o != s]
        own, other = [], []
        for _ in range(DRAWS):
            ci = rng.choice(half, K, replace=False)
            own.append(float(((m(qx, x[ci][None], y[ci][None]) - qy) ** 2).mean()))
            o = others[rng.integers(len(others))]
            ox, oy = data[o]
            oi = rng.choice(len(oy) // 2, K, replace=False)
            other.append(float(((m(qx, ox[oi][None], oy[oi][None]) - qy) ** 2).mean()))
        out.append({"seed": seed, "subject": s, "own": float(np.mean(own)), "other": float(np.mean(other))})
    return out


if __name__ == "__main__":
    subj = load(sys.argv[1])
    seeds = [int(v) for v in sys.argv[3].split(",")]
    ids = sorted(subj)
    res = []
    for seed in seeds:
        for f, test in enumerate(folds(ids, seed)):
            tr = [s for s in ids if s not in test]
            data = prepare(subj, ids, Norm(subj, tr))
            m = train("meta", data, tr, seed)
            res += own_vs_other(m, data, test, seed)
            print("control", seed, f, flush=True)
    with open(sys.argv[2], "w") as fh:
        json.dump(res, fh)
