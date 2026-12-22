import os

os.environ["OPENBLAS_NUM_THREADS"] = "8"
import csv
import json

import numpy as np
from scipy.linalg import eigh, svdvals
from scipy.stats import spearmanr

from shared.paths import P

R = P / "results"
tags = ["dense", "pruned_10", "pruned_20"]
H = {t: np.load(R / t / "test_hidden.npy", mmap_mode="r") for t in tags}
V = np.load(R / "dense/validation_hidden.npy", mmap_mode="r")
rows = []
triu = np.triu_indices(450, 1)


def geometry(X):
    """Measure the effective dimensionality of a representation matrix."""
    X = X.astype(np.float64)
    center = X - X.mean(0)
    gram = center @ center.T
    e, U = eigh(gram)
    order = np.argsort(e)[::-1]
    e = np.maximum(e[order], 0)
    U = U[:, order]
    rank = int(np.sum(e > e[0] * 1e-10))
    energy = np.cumsum(e) / e.sum()
    k99 = int(np.searchsorted(energy, 0.99) + 1)
    k = min(k99, 50, rank)
    Q = center.T @ U[:, :10] / np.sqrt(e[:10])[None, :]
    Xnorm = X / np.linalg.norm(X, axis=1, keepdims=True)
    distance = (1 - Xnorm @ Xnorm.T)[triu]
    return {
        "U": U[:, :k],
        "Q": Q,
        "k": k,
        "k99": k99,
        "retained": float(energy[k - 1]),
        "distance": distance,
    }


for l in range(28):
    X = H["dense"][:, l]
    gd = geometry(X)
    threshold = 0.01 * float(np.sqrt(np.mean(np.square(V[:, l], dtype=np.float64))))
    for t in tags[1:]:
        Y = H[t][:, l]
        gp = geometry(Y)
        cc = svdvals(gd["U"].T @ gp["U"])
        angles = np.degrees(np.arccos(np.clip(svdvals(gd["Q"].T @ gp["Q"]), 0, 1)))
        rows.append(
            {
                "model": t,
                "layer": l + 1,
                "n": 450,
                "rsa_spearman_cosine_distance": float(
                    spearmanr(gd["distance"], gp["distance"]).statistic
                ),
                "svcca_99pct_cap50": float(cc.mean()),
                "dense_components": gd["k"],
                "pruned_components": gp["k"],
                "dense_retained_variance": gd["retained"],
                "pruned_retained_variance": gp["retained"],
                "principal_angle_top10_mean_deg": float(angles.mean()),
                "principal_angle_top10_max_deg": float(angles.max()),
                "principal_angles_deg": angles.tolist(),
                "dense_exact_zero_fraction": float(np.mean(X == 0)),
                "pruned_exact_zero_fraction": float(np.mean(Y == 0)),
                "near_zero_threshold": threshold,
                "dense_near_zero_fraction": float(np.mean(np.abs(X) <= threshold)),
                "pruned_near_zero_fraction": float(np.mean(np.abs(Y) <= threshold)),
            }
        )
    print("SUPPLEMENTARY_LAYER", l + 1, flush=True)
output = []
D = np.load(R / "dense/test_logp.npy", mmap_mode="r")
for t in tags[1:]:
    P = np.load(R / t / "test_logp.npy", mmap_mode="r")
    sim = []
    for i in range(len(D)):
        d = D[i].astype(np.float64)
        p = P[i].astype(np.float64)
        d -= d.mean()
        p -= p.mean()
        sim.append(float(np.dot(d, p) / (np.linalg.norm(d) * np.linalg.norm(p))))
    output.append(
        {
            "model": t,
            "mean_centered_logit_cosine": float(np.mean(sim)),
            "per_question": sim,
        }
    )
config = {
    "rsa": "Spearman correlation of upper-triangle cosine-distance representational dissimilarity matrices; paired questions",
    "svcca": "Within-sample descriptive SVCCA: independent centered SVD reductions to 99% variance, capped at 50 components to limit high-dimensional CCA degeneracy; mean canonical correlation. Report retained variance; cap may prevent reaching 99%. No out-of-sample CCA generalization claim.",
    "principal_angles": "Top 10 centered feature-space PCs in the common 3072-dimensional coordinate system; all 10 angles saved, mean/max reported. PCA bases fitted on the measurement set as part of this descriptive statistic, not reused for visualization.",
    "sparsity": "Residual block outputs, not FFN intermediates; exact-zero and near-zero fractions. Near-zero threshold fixed as 1% of dense validation RMS for each layer, shared by all models. BF16 exact zeros are numerical, not evidence of removed residual channels.",
    "logit_similarity": "Per-question cosine of vocabulary-centered logits. Reconstructed exactly up to stored numerical precision by centering log-softmax vectors; their common log-normalizer cancels.",
    "scope": "Supplementary descriptive metrics on all 450 fixed MMLU questions; computed after primary results, no thresholds tuned to task labels.",
}
(R / "supplementary_metrics.json").write_text(
    json.dumps({"config": config, "layers": rows, "output": output}, indent=2)
)
with (R / "supplementary_metrics.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
for a, key, title in zip(
    ax.flat,
    [
        "rsa_spearman_cosine_distance",
        "svcca_99pct_cap50",
        "principal_angle_top10_mean_deg",
        "pruned_near_zero_fraction",
    ],
    [
        "RSA: cosine-distance Spearman",
        "SVCCA (99% variance, cap 50)",
        "Mean top-10 feature-subspace angle",
        "Near-zero residual fraction",
    ],
):
    for t, c in [("pruned_10", "#e69f00"), ("pruned_20", "#c54540")]:
        rr = [r for r in rows if r["model"] == t]
        a.plot([r["layer"] for r in rr], [r[key] for r in rr], label=t, color=c)
    if key == "pruned_near_zero_fraction":
        rr = [r for r in rows if r["model"] == "pruned_10"]
        a.plot(
            [r["layer"] for r in rr],
            [r["dense_near_zero_fraction"] for r in rr],
            label="dense",
            color="#2764a5",
        )
    a.set(xlabel="Block", title=title)
    a.grid(alpha=0.2)
ax[0, 0].legend()
ax[1, 1].legend()
fig.savefig(R / "figures/10_supplementary.png", dpi=180, bbox_inches="tight")
fig.savefig(R / "figures/10_supplementary.pdf", bbox_inches="tight")
print("SUPPLEMENTARY_COMPLETE", flush=True)
