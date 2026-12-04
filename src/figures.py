import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1]
F = sys.argv[2]
KS = ["1", "2", "5", "10", "25", "50", "100", "200"]
BLUE = "#2F5496"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def boot_ci(v, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    b = [np.mean(rng.choice(v, len(v))) for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def q1():
    r = pd.DataFrame(json.load(open(f"{R}/q1.json")))
    m = r.groupby("subject")[["global"] + KS].mean()
    rel = {k: 100 * (1 - m[k] / m["global"]) for k in KS}
    mean = [rel[k].mean() for k in KS]
    ci = np.array([boot_ci(rel[k].values) for k in KS])
    x = [int(k) for k in KS]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.fill_between(x, ci[:, 0], ci[:, 1], color=BLUE, alpha=0.18, lw=0)
    ax.plot(x, mean, "o-", color=BLUE)
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(KS)
    ax.set_xlabel("Context heartbeats from the new patient (k)")
    ax.set_ylabel("Error reduction vs. one model\nfor everyone (%)")
    fig.tight_layout()
    fig.savefig(f"{F}/fig1_context_size.png", dpi=200)
    summary = {
        "n_subjects": int(len(m)),
        "global_mse_mean": float(m["global"].mean()),
        "per_k": {k: {"mse_mean": float(m[k].mean()), "rel_mean_pct": float(rel[k].mean()),
                      "rel_median_pct": float(rel[k].median()),
                      "ci_low": float(c[0]), "ci_high": float(c[1]),
                      "n_better": int((m[k] < m["global"]).sum())}
                  for k, c in zip(KS, ci)},
    }
    return summary


def q2():
    r = pd.DataFrame(json.load(open(f"{R}/q2.json")))
    r["n_bin"] = r["n_train"].where(r["n_train"] <= 16, -1)
    bins = sorted(r["n_bin"].unique(), key=lambda v: 99 if v < 0 else v)
    labels = [str(v) if v > 0 else "all (~34)" for v in bins]
    pos = np.arange(len(bins))
    out = {}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.1))
    g_mse, p_mse = [], []
    for k, style, col in [("10", "o-", BLUE), ("50", "s--", "black")]:
        ys, lo, hi = [], [], []
        for n in bins:
            g = r[r["n_bin"] == n]
            m = g.groupby("subject")[["global", k]].mean()
            rel = 100 * (1 - m[k] / m["global"])
            c = boot_ci(rel.values)
            ys.append(rel.mean()); lo.append(c[0]); hi.append(c[1])
            d = out.setdefault(str(n), {})
            d[f"k{k}_rel_mean_pct"] = float(rel.mean())
            d[f"k{k}_ci"] = [float(c[0]), float(c[1])]
            d["global_mse_mean"] = float(m["global"].mean())
            d[f"k{k}_mse_mean"] = float(m[k].mean())
            if k == "10":
                g_mse.append(m["global"].mean()); p_mse.append(m[k].mean())
        a2.plot(pos, ys, style, color=col, label=f"k = {k}")
        a2.fill_between(pos, lo, hi, color=col, alpha=0.12, lw=0)
    a1.plot(pos, g_mse, "o--", color="gray", label="One model for everyone")
    a1.plot(pos, p_mse, "o-", color=BLUE, label="Personalized (k = 10)")
    a1.set_ylabel("Forecast error (MSE)")
    a1.legend(frameon=False)
    a2.axhline(0, color="gray", ls="--", lw=1)
    a2.set_ylabel("Error reduction (%)")
    a2.legend(frameon=False)
    for a in (a1, a2):
        a.set_xticks(pos)
        a.set_xticklabels(labels)
        a.set_xlabel("Number of training patients")
    fig.tight_layout()
    fig.savefig(f"{F}/fig2_training_patients.png", dpi=200)
    return out


def control():
    r = pd.DataFrame(json.load(open(f"{R}/control.json")))
    m = r.groupby("subject")[["own", "other"]].mean()
    rel = 100 * (m["other"] / m["own"] - 1)
    return {"own_mse_mean": float(m["own"].mean()), "other_mse_mean": float(m["other"].mean()),
            "other_worse_pct_mean": float(rel.mean()), "other_worse_pct_median": float(rel.median()),
            "n_own_better": int((m["own"] < m["other"]).sum()), "n": int(len(m))}


if __name__ == "__main__":
    s = {}
    for name, fn in [("q1", q1), ("q2", q2), ("control", control)]:
        try:
            s[name] = fn()
        except FileNotFoundError:
            pass
    json.dump(s, open(f"{R}/summary.json", "w"), indent=1)
    print(json.dumps(s, indent=1))
