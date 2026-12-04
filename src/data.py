import os
import sys
import numpy as np
import wfdb
from scipy.signal import medfilt

FS = 360
PRE = 90
POST = 166
STEP = 4
HIST = 3
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ")
PACED = {"102", "104", "107", "217"}
SAME_SUBJECT = {"202": "201"}


def remove_baseline(x):
    b = medfilt(x, 71)
    b = medfilt(b, 215)
    return x - b


def load_record(path):
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    names = [n.upper() for n in rec.sig_name]
    ch = names.index("MLII") if "MLII" in names else 0
    x = remove_baseline(rec.p_signal[:, ch].astype(np.float64))
    keep = [i for i, s in enumerate(ann.symbol) if s in BEAT_SYMBOLS]
    r = np.asarray(ann.sample)[keep]
    beats, rr = [], []
    for j in range(1, len(r)):
        c = r[j]
        if c - PRE < 0 or c + POST > len(x):
            continue
        beats.append(x[c - PRE:c + POST:STEP])
        rr.append((r[j] - r[j - 1]) / FS)
    return np.asarray(beats, np.float32), np.asarray(rr, np.float32)


def make_items(beats, rr):
    n = len(beats)
    hist, nxt = [], []
    for i in range(HIST, n):
        h = np.concatenate([beats[i - HIST:i].ravel(), rr[i - HIST:i]])
        hist.append(h)
        nxt.append(beats[i])
    return np.asarray(hist, np.float32), np.asarray(nxt, np.float32)


def build(raw_dir, out_file):
    recs = sorted({f[:-4] for f in os.listdir(raw_dir) if f.endswith(".hea")})
    recs = [r for r in recs if r.isdigit() and r not in PACED]
    subjects = {}
    for r in recs:
        b, rr = load_record(os.path.join(raw_dir, r))
        s = SAME_SUBJECT.get(r, r)
        h, y = make_items(b, rr)
        if s in subjects:
            subjects[s][0].append(h)
            subjects[s][1].append(y)
        else:
            subjects[s] = ([h], [y])
        print(r, len(y))
    out = {}
    for s, (hs, ys) in subjects.items():
        out[f"{s}_x"] = np.concatenate(hs)
        out[f"{s}_y"] = np.concatenate(ys)
    np.savez_compressed(out_file, **out)
    print("subjects", len(subjects))


def load(npz_file):
    d = np.load(npz_file)
    ids = sorted({k[:-2] for k in d.files})
    return {s: (d[f"{s}_x"], d[f"{s}_y"]) for s in ids}


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
