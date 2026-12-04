import sys
import json
import time
import numpy as np
import torch
from data import load
from model import GlobalForecaster, MetaForecaster

torch.set_num_threads(2)
K_EVAL = [1, 2, 5, 10, 25, 50, 100, 200]
STEPS = 3000
P = 16
Q = 32
K_MAX = 64
N_FOLDS = 5
DRAWS = 5
MAX_QUERY = 400


class Norm:
    def __init__(self, subj, ids):
        x = np.concatenate([subj[s][0] for s in ids])
        y = np.concatenate([subj[s][1] for s in ids])
        self.xm, self.xs = x.mean(0), x.std(0) + 1e-6
        self.ym, self.ys = y.mean(), y.std() + 1e-6

    def __call__(self, x, y):
        return (x - self.xm) / self.xs, (y - self.ym) / self.ys


def prepare(subj, ids, norm):
    out = {}
    for s in ids:
        x, y = norm(*subj[s])
        out[s] = (torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    return out


def train(kind, data, ids, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_dim = data[ids[0]][0].shape[1]
    y_dim = data[ids[0]][1].shape[1]
    m = MetaForecaster(x_dim, y_dim) if kind == "meta" else GlobalForecaster(x_dim, y_dim)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for step in range(STEPS):
        batch = rng.choice(ids, size=min(P, len(ids)), replace=len(ids) < P)
        k = int(rng.integers(1, K_MAX + 1))
        cx, cy, qx, qy = [], [], [], []
        for s in batch:
            x, y = data[s]
            n = len(y)
            ci = rng.choice(n, k, replace=False)
            qi = rng.choice(n, Q, replace=False)
            cx.append(x[ci]); cy.append(y[ci]); qx.append(x[qi]); qy.append(y[qi])
        cx, cy, qx, qy = map(torch.stack, (cx, cy, qx, qy))
        loss = ((m(qx, cx, cy) - qy) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval()
    return m


@torch.no_grad()
def evaluate(m, data, ids, ks, seed):
    rng = np.random.default_rng(1000 + seed)
    res = {}
    for s in ids:
        x, y = data[s]
        half = len(y) // 2
        qi = np.arange(half, len(y))
        if len(qi) > MAX_QUERY:
            qi = rng.choice(qi, MAX_QUERY, replace=False)
        qx, qy = x[qi][None], y[qi][None]
        row = {}
        if isinstance(m, GlobalForecaster):
            row["global"] = float(((m(qx) - qy) ** 2).mean())
        else:
            for k in ks:
                errs = []
                for _ in range(DRAWS):
                    ci = rng.choice(half, min(k, half), replace=False)
                    errs.append(float(((m(qx, x[ci][None], y[ci][None]) - qy) ** 2).mean()))
                row[str(k)] = float(np.mean(errs))
        res[s] = row
    return res


def folds(ids, seed):
    rng = np.random.default_rng(seed)
    p = rng.permutation(ids)
    return [list(p[i::N_FOLDS]) for i in range(N_FOLDS)]


def q1(subj, seeds):
    out = []
    ids = sorted(subj)
    for seed in seeds:
        for f, test in enumerate(folds(ids, seed)):
            tr = [s for s in ids if s not in test]
            norm = Norm(subj, tr)
            data = prepare(subj, ids, norm)
            t = time.time()
            g = train("global", data, tr, seed)
            mm = train("meta", data, tr, seed)
            eg = evaluate(g, data, test, K_EVAL, seed)
            em = evaluate(mm, data, test, K_EVAL, seed)
            for s in test:
                out.append({"seed": seed, "fold": f, "subject": s, "global": eg[s]["global"], **em[s]})
            print("q1", seed, f, round(time.time() - t, 1), flush=True)
    return out


def q2(subj, seeds, sizes):
    out = []
    ids = sorted(subj)
    for seed in seeds:
        for f, test in enumerate(folds(ids, seed)):
            tr_all = [s for s in ids if s not in test]
            rng = np.random.default_rng(seed * 100 + f)
            data = prepare(subj, ids, Norm(subj, tr_all))
            for n in sizes:
                tr = list(rng.choice(tr_all, min(n, len(tr_all)), replace=False))
                g = train("global", data, tr, seed)
                mm = train("meta", data, tr, seed)
                eg = evaluate(g, data, test, [10, 50], seed)
                em = evaluate(mm, data, test, [10, 50], seed)
                for s in test:
                    out.append({"seed": seed, "fold": f, "n_train": len(tr), "subject": s,
                                "global": eg[s]["global"], **em[s]})
                print("q2", seed, f, n, flush=True)
    return out


if __name__ == "__main__":
    npz, which, out_file = sys.argv[1], sys.argv[2], sys.argv[3]
    seeds = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0, 1]
    subj = load(npz)
    if which == "q1":
        res = q1(subj, seeds)
    else:
        res = q2(subj, seeds, [4, 8, 16, 1000])
    with open(out_file, "w") as fh:
        json.dump(res, fh)
