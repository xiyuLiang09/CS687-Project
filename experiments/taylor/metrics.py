"""Paired shift metrics, question bootstrap, shared-coordinate scientific figures."""

import os

from shared.paths import dump

os.environ["OPENBLAS_NUM_THREADS"] = "8"
import csv
import re

import matplotlib
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from shared.paths import P as ROOT

R = ROOT / "results"
F = R / "figures"
F.mkdir(parents=True, exist_ok=True)
TAGS = ["dense", "pruned_10", "pruned_20"]
COLORS = ["#2764a5", "#e69f00", "#c54540"]
LABELS = ["Dense", "10% FFN pruned", "20% FFN pruned"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "figure.dpi": 140,
        "savefig.dpi": 180,
    }
)


from shared.paths import read as load


def save(name, fig):
    """Export a pilot figure in each supported format."""
    fig.savefig(F / (name + ".png"), bbox_inches="tight")
    fig.savefig(F / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def interval(values, strata=None):
    """Estimate a bootstrap interval with optional stratification."""
    v = np.array(values, dtype=float)
    rng = np.random.default_rng(687)
    if strata is None:
        draws = rng.integers(0, len(v), (1000, len(v)))
    else:
        groups = [np.where(strata == x)[0] for x in sorted(set(strata))]
        draws = np.concatenate(
            [g[rng.integers(0, len(g), (1000, len(g)))] for g in groups], axis=1
        )
    return np.quantile(v[draws].mean(1), [0.025, 0.975]).tolist()


def centered(K):
    """Double-center a Gram matrix."""
    return K - K.mean(0)[None, :] - K.mean(1)[:, None] + K.mean()


def metrics(X, Y, sigma2):
    """Compare Dense and pruned activations in a common coordinate system."""
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    Kx = X @ X.T
    Ky = Y @ Y.T
    Kxy = X @ Y.T
    A = centered(Kx)
    B = centered(Ky)
    cka = float((A * B).sum() / np.sqrt((A * A).sum() * (B * B).sum()))
    dx = np.maximum(np.diag(Kx)[:, None] + np.diag(Kx)[None, :] - 2 * Kx, 0)
    dy = np.maximum(np.diag(Ky)[:, None] + np.diag(Ky)[None, :] - 2 * Ky, 0)
    dxy = np.maximum(np.diag(Kx)[:, None] + np.diag(Ky)[None, :] - 2 * Kxy, 0)
    H = (
        np.exp(-dx / (2 * sigma2))
        + np.exp(-dy / (2 * sigma2))
        - np.exp(-dxy / (2 * sigma2))
        - np.exp(-dxy.T / (2 * sigma2))
    )
    mmd = float(H.mean())
    paired_u = float((H.sum() - np.trace(H)) / (len(X) * (len(X) - 1)))
    nmse = float(np.square(X - Y).sum() / np.square(X).sum())
    cosine = float(
        np.mean(
            (X * Y).sum(1) / (np.linalg.norm(X, axis=1) * np.linalg.norm(Y, axis=1))
        )
    )
    return {
        "mmd2_v": mmd,
        "mmd2_paired_u": paired_u,
        "linear_cka": cka,
        "normalized_mse": nmse,
        "mean_cosine": cosine,
        "dense_mean_norm": float(np.linalg.norm(X, axis=1).mean()),
        "pruned_mean_norm": float(np.linalg.norm(Y, axis=1).mean()),
        "dense_channel_variance_mean": float(X.var(0).mean()),
        "pruned_channel_variance_mean": float(Y.var(0).mean()),
    }


H = {t: np.load(R / t / "test_hidden.npy", mmap_mode="r") for t in TAGS}
V = np.load(R / "dense/validation_hidden.npy", mmap_mode="r")
Q = {t: load(R / t / "mmlu.json") for t in TAGS}
S = {t: load(R / t / "summary.json") for t in TAGS}
# Parser sensitivity declared after observing dense punctuation, before pruned results.
for tag in TAGS:
    for q in Q[tag]:
        valid = re.fullmatch(r"[ABCD][.]?", q["generation"]) is not None
        pred = "ABCD".index(q["generation"][0]) if valid else None
        q["normalized_generation_correct"] = int(pred == q["gold"])
        q["normalized_format_failure"] = int(not valid)
    S[tag]["mmlu_normalized_generation_accuracy"] = float(
        np.mean([q["normalized_generation_correct"] for q in Q[tag]])
    )
    S[tag]["mmlu_normalized_format_failure"] = float(
        np.mean([q["normalized_format_failure"] for q in Q[tag]])
    )
    dump(R / tag / "mmlu.json", Q[tag])
    dump(R / tag / "summary.json", S[tag])
ids = [x["id"] for x in Q["dense"]]
for t in TAGS:
    assert [x["id"] for x in Q[t]] == ids
subjects = np.array([x["subject"] for x in Q["dense"]])
domains = np.array([x["domain"] for x in Q["dense"]])
domain_names = sorted(set(domains))
sigmas = []
for layer in range(28):
    distances = pdist(V[:, layer].astype(np.float64), "sqeuclidean")
    sigmas.append(float(np.median(distances[distances > 0])))
assert all(x > 0 for x in sigmas)
dump(
    R / "metric_config.json",
    {
        "rbf": "exp(-||x-y||^2/(2*sigma^2))",
        "sigma2_by_layer": sigmas,
        "bandwidth_fit": "median pairwise squared distance on 90 dense validation last-token states only",
        "mmd": "V statistic for primary nonnegative descriptive comparison; paired U estimate also reported and may be negative",
        "normalized_mse": "sum over paired examples of squared difference / dense sum of squared activations; no recentering/rescaling",
        "cka": "centered linear Gram matrices; sample correspondence retained",
        "output_kl": "full vocabulary KL(p_dense || p_pruned), same final prompt token; natural logarithms",
        "bootstrap": "1000 paired question resamples stratified by subject for performance deltas; no claims of seed-level uncertainty",
        "pca": "fit dense validation independently per layer, then same fixed transform for all models",
        "statistical_scope": "single calibration seed and pilot subsets; MMD point estimates are not significance tests",
    },
)
rows = []
associations = []
per_example = {}
performance = []
for tag in TAGS[1:]:
    Dlp = np.load(R / "dense/test_logp.npy", mmap_mode="r")
    Plp = np.load(R / tag / "test_logp.npy", mmap_mode="r")
    kl = np.zeros(len(ids))
    for i in range(len(ids)):
        d = Dlp[i].astype(np.float64)
        p = Plp[i].astype(np.float64)
        kl[i] = np.dot(np.exp(d), d - p)
    assert kl.min() > -1e-5
    delta_nll = np.array(
        [p["answer_nll"] - d["answer_nll"] for p, d in zip(Q[tag], Q["dense"])]
    )
    normerr = np.square(H[tag] - H["dense"]).sum(2) / np.square(H["dense"]).sum(2)
    np.savez_compressed(
        R / (tag + "_paired_metrics.npz"),
        kl=kl,
        delta_nll=delta_nll,
        per_question_nmse=normerr,
    )
    per_example[tag] = (kl, delta_nll, normerr)
    for group in ["all"] + domain_names:
        ix = np.arange(len(ids)) if group == "all" else np.where(domains == group)[0]
        for layer in range(28):
            rows.append(
                {
                    "model": tag,
                    "domain": group,
                    "layer": layer + 1,
                    "n": len(ix),
                    **metrics(H["dense"][ix, layer], H[tag][ix, layer], sigmas[layer]),
                }
            )
        accdelta = np.array(
            [Q[tag][i]["correct"] - Q["dense"][i]["correct"] for i in ix]
        )
        gendelta = np.array(
            [
                Q[tag][i]["generation_correct"] - Q["dense"][i]["generation_correct"]
                for i in ix
            ]
        )
        transitions = {
            f"{a}_to_{b}": sum(
                Q["dense"][i]["correct"] == a and Q[tag][i]["correct"] == b for i in ix
            )
            for a in [0, 1]
            for b in [0, 1]
        }
        performance.append(
            {
                "model": tag,
                "domain": group,
                "n": len(ix),
                "likelihood_accuracy_delta": float(accdelta.mean()),
                "likelihood_delta_ci95": interval(accdelta, subjects[ix]),
                "generation_accuracy_delta": float(gendelta.mean()),
                "generation_delta_ci95": interval(gendelta, subjects[ix]),
                "normalized_generation_accuracy_delta": float(
                    np.mean(
                        [
                            Q[tag][i]["normalized_generation_correct"]
                            - Q["dense"][i]["normalized_generation_correct"]
                            for i in ix
                        ]
                    )
                ),
                "nll_delta": float(delta_nll[ix].mean()),
                "nll_delta_ci95": interval(delta_nll[ix], subjects[ix]),
                "output_kl": float(kl[ix].mean()),
                "output_kl_ci95": interval(kl[ix], subjects[ix]),
                "transitions": transitions,
            }
        )
    for layer in range(28):
        rho = spearmanr(normerr[:, layer], delta_nll).statistic
        associations.append(
            {
                "model": tag,
                "layer": layer + 1,
                "spearman_question_nmse_vs_delta_nll": float(rho),
                "n": len(ids),
                "caution": "descriptive association; input difficulty/domain confounding; layers are not independent replicates",
            }
        )
gsm_comparison = []
G = {t: load(R / t / "gsm8k.json") for t in TAGS}
for tag in TAGS[1:]:
    assert [x["id"] for x in G[tag]] == [x["id"] for x in G["dense"]]
    diff = np.array([p["correct"] - d["correct"] for p, d in zip(G[tag], G["dense"])])
    gsm_comparison.append(
        {
            "model": tag,
            "n": len(diff),
            "accuracy_delta": float(diff.mean()),
            "paired_ci95": interval(diff),
            "dense_truncation": S["dense"]["gsm8k_truncation"],
            "pruned_truncation": S[tag]["gsm8k_truncation"],
        }
    )
dump(R / "gsm8k_comparison.json", gsm_comparison)
with (R / "layer_metrics.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
dump(R / "layer_metrics.json", rows)
dump(R / "performance_comparison.json", performance)
dump(R / "associations.json", associations)
# All channels, unchanged channel index and a common magnitude scale.
C = {t: np.load(R / t / "test_channel_abs.npy") for t in TAGS}
vmax = max(x.max() for x in C.values())
vmin = max(min(x[x > 0].min() for x in C.values()), 1e-5)
fig, ax = plt.subplots(1, 3, figsize=(16, 5), sharey=True, layout="constrained")
for a, t, title in zip(ax, TAGS, LABELS):
    im = a.imshow(
        C[t],
        aspect="auto",
        origin="lower",
        extent=[0, 3072, 0.5, 28.5],
        norm=LogNorm(vmin=vmin, vmax=vmax),
        cmap="magma",
    )
    a.set_title(title)
    a.set_xlabel("Residual channel (fixed index)")
ax[0].set_ylabel("Transformer block")
fig.colorbar(im, ax=ax, shrink=0.8, label="Mean |activation| over all prompt tokens")
save("01_channel_magnitude_heatmaps", fig)
fig = plt.figure(figsize=(18, 5.8))
fig.subplots_adjust(left=0.01, right=0.91, bottom=0.14, top=0.84, wspace=0.02)
x, y = np.meshgrid(np.arange(12, 3072, 24), np.arange(1, 29))
for k, t in enumerate(TAGS):
    a = fig.add_subplot(1, 3, k + 1, projection="3d")
    z = C[t].reshape(28, 128, 24).mean(2)
    a.plot_surface(
        x,
        y,
        z,
        cmap="coolwarm",
        norm=LogNorm(
            vmin=min(C[v].reshape(28, 128, 24).mean(2).min() for v in TAGS),
            vmax=max(C[v].reshape(28, 128, 24).mean(2).max() for v in TAGS),
        ),
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=True,
    )
    a.set_xlabel("Channel (24-channel bins)")
    a.set_ylabel("Block")
    a.set_zlabel("Mean |activation|" if k == 0 else "", fontsize=9, labelpad=2)
    a.tick_params(labelsize=8)
    a.set_zlim(0, max(C[v].reshape(28, 128, 24).mean(2).max() for v in TAGS))
    a.view_init(25, -60)
    a.set_title(LABELS[k])
fig.suptitle("Layer-wise channel magnitude | same coordinates and scales", y=0.96)
save("02_layer_channel_3d", fig)
fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True, layout="constrained")
ratios = [np.log2((C[t] + 1e-8) / (C["dense"] + 1e-8)) for t in TAGS[1:]]
bound = max(abs(x).max() for x in ratios)
for a, t, z in zip(ax, TAGS[1:], ratios):
    im = a.imshow(
        z,
        aspect="auto",
        origin="lower",
        extent=[0, 3072, 0.5, 28.5],
        cmap="RdBu_r",
        vmin=-bound,
        vmax=bound,
    )
    a.set_title(t)
    a.set_xlabel("Residual channel")
ax[0].set_ylabel("Block")
fig.colorbar(im, ax=ax, label="log2(pruned / dense mean |activation|)", shrink=0.8)
save("03_channel_amplitude_shift", fig)
fig, ax = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
for a, key, title in zip(
    ax.flat,
    ["mmd2_v", "linear_cka", "normalized_mse", "mean_cosine"],
    [
        "RBF MMD² (validation bandwidth)",
        "Linear CKA",
        "Normalized MSE",
        "Mean paired cosine",
    ],
):
    for tag, col, label in zip(TAGS[1:], COLORS[1:], LABELS[1:]):
        rr = [r for r in rows if r["model"] == tag and r["domain"] == "all"]
        a.plot([r["layer"] for r in rr], [r[key] for r in rr], color=col, label=label)
    a.set(xlabel="Block", title=title)
    a.grid(alpha=0.2)
ax[0, 0].legend()
save("04_shift_by_layer", fig)
fig, ax = plt.subplots(4, 7, figsize=(21, 12))
for layer, a in enumerate(ax.flat):
    pca = PCA(n_components=2, svd_solver="randomized", random_state=687).fit(
        V[:, layer]
    )
    for tag, col, label in zip(TAGS, COLORS, LABELS):
        xy = pca.transform(H[tag][:, layer])
        a.scatter(
            xy[:, 0], xy[:, 1], s=3, alpha=0.25, color=col, label=label, rasterized=True
        )
    a.set_title("Block " + str(layer + 1), fontsize=10)
    a.tick_params(labelsize=7)
handles, labels = ax.flat[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.965),
    frameon=False,
    ncol=3,
    markerscale=3,
)
fig.suptitle(
    "Every layer: one fixed PCA transform fit on dense validation states", y=0.995
)
fig.tight_layout(rect=(0, 0, 1, 0.94))
save("05_pca_all_28_layers", fig)
fig, ax = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
for tag, col, label in zip(TAGS, COLORS, LABELS):
    norms = np.linalg.norm(H[tag], axis=2)
    lo, med, hi = np.quantile(norms, [0.1, 0.5, 0.9], axis=0)
    ax[0].plot(np.arange(1, 29), med, color=col, label=label)
    ax[0].fill_between(np.arange(1, 29), lo, hi, color=col, alpha=0.12)
    ax[1].hist(
        np.log10(norms[:, -1]),
        bins=30,
        density=True,
        histtype="step",
        lw=2,
        color=col,
        label=label,
    )
ax[0].set(
    xlabel="Block", ylabel="L2 norm", title="Last-token norm: median and 10–90% range"
)
ax[0].legend()
ax[1].set(
    xlabel="log10 L2 norm", ylabel="Density", title="Final-block representation norm"
)
save("06_norm_distributions", fig)
fig, ax = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
for a, key, title in zip(
    ax,
    ["mmlu_accuracy", "mmlu_normalized_generation_accuracy", "gsm8k_accuracy"],
    [
        "MMLU candidate likelihood (n=450)",
        "MMLU normalized generation (n=450)",
        "GSM8K generation (n=128)",
    ],
):
    vals = [S[t][key] for t in TAGS]
    a.bar(LABELS, vals, color=COLORS)
    a.set_ylim(0, 1)
    a.set_title(title)
    a.tick_params(axis="x", rotation=15)
    for i, v in enumerate(vals):
        a.text(i, v + 0.02, f"{v:.1%}", ha="center")
save("07_performance", fig)
fig, ax = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
for a, tag, col in zip(ax, TAGS[1:], COLORS[1:]):
    kl, dn, nmse = per_example[tag]
    a.scatter(nmse[:, -1], dn, s=9, alpha=0.5, color=col)
    rho = spearmanr(nmse[:, -1], dn).statistic
    a.axhline(0, color="gray", lw=0.8)
    a.set(
        xlabel="Final-block per-question normalized squared error",
        ylabel="Change in answer-token NLL",
        title=f"{tag}: Spearman rho={rho:.3f} (descriptive)",
    )
save("08_shift_performance_association", fig)
# Check metric identities; a numerical invariant, not a benchmark result.
selfcheck = metrics(H["dense"][:30, 0], H["dense"][:30, 0], sigmas[0])
assert (
    abs(selfcheck["mmd2_v"]) < 1e-10
    and abs(selfcheck["linear_cka"] - 1) < 1e-10
    and selfcheck["normalized_mse"] == 0
)
dump(R / "metric_selfcheck.json", selfcheck)
print("ANALYSIS_COMPLETE", flush=True)
