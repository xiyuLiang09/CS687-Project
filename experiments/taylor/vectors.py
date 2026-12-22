import os

os.environ["OPENBLAS_NUM_THREADS"] = "8"
import json

import numpy as np
from scipy.linalg import eigh

from shared.paths import P

R = P / "results"
T = ["dense", "pruned_10", "pruned_20"]
H = {t: np.load(R / t / "test_hidden.npy", mmap_mode="r") for t in T}
V = np.load(R / "dense/validation_hidden.npy", mmap_mode="r")
ids = [json.loads((R / t / "test_ids.json").read_text()) for t in T]
assert ids[0] == ids[1] == ids[2]
O = {
    "config": {
        "n": 450,
        "channels": 3072,
        "layers": 28,
        "position": "Last prompt token, block output",
        "density": "All 450*3072 scalar activations per model per layer, no channel subsampling or averaging",
        "cdf": "Full-range empirical distribution of all scalar activations, stored at common quantile ranks including tails",
        "projection": "All 3072 coordinates of each question form one vector; fit centered PC1/PC2 on 90 dense validation vectors, apply same mean and basis to all models",
        "interpretation": "Pooled scalar density discards channel identity; 2D vector projection is not a complete joint distribution",
    },
    "layers": [],
}
for l in range(28):
    v = np.asarray(V[:, l], dtype=np.float64)
    mu = v.mean(0)
    z = v - mu
    e, u = eigh(z @ z.T, subset_by_index=[88, 89])
    e = e[::-1]
    u = u[:, ::-1]
    P = z.T @ u / np.sqrt(e)[None, :]
    for j in range(2):
        P[:, j] *= 1 if P[np.argmax(np.abs(P[:, j])), j] >= 0 else -1
    item = {
        "layer": l + 1,
        "pc_validation_explained": (e / np.square(z).sum()).tolist(),
        "cdf_linthresh": float(np.std(v)),
        "models": {},
    }
    for t in T:
        x = np.asarray(H[t][:, l], dtype=np.float64)
        a = np.sort(x.ravel())
        n = len(a)
        ranks = np.unique(
            np.concatenate(
                [
                    np.linspace(0, n - 1, 1001, dtype=int),
                    np.geomspace(1, n, 160).astype(int) - 1,
                    n - np.geomspace(1, n, 160).astype(int),
                ]
            )
        )
        ranks = np.clip(ranks, 0, n - 1)
        values = a[ranks]
        cum = np.searchsorted(a, values, side="right") / n
        item["models"][t] = {
            "projection": ((x - mu) @ P).tolist(),
            "cdf_values": values.tolist(),
            "cdf_prob": cum.tolist(),
            "min": float(a[0]),
            "max": float(a[-1]),
            "scalar_count": n,
        }
    O["layers"].append(item)
    print("ALL_CHANNELS_LAYER", l + 1, flush=True)
(R / "activation_distributions/layer_vectors.json").write_text(
    json.dumps(O, separators=(",", ":"), allow_nan=False)
)
print("ALL_CHANNELS_COMPLETE", flush=True)
