import os

os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["OMP_NUM_THREADS"] = "8"
import hashlib
import json

import numpy as np
from scipy.linalg import eigh, svdvals
from scipy.special import logsumexp

from shared.paths import P

R = P / "results"
tags = ["dense", "pruned_10", "pruned_20"]
H = {t: np.load(R / t / "test_hidden.npy", mmap_mode="r") for t in tags}
V = np.load(R / "dense/validation_hidden.npy", mmap_mode="r")
data = json.loads((P / "data/prepared.json").read_text())
choices = data["choice_ids"]
ids = {t: json.loads((R / t / "test_ids.json").read_text()) for t in tags}
assert ids["dense"] == ids["pruned_10"] == ids["pruned_20"]
old = json.loads((R / "layer_metrics.json").read_text())
old = {(r["model"], r["layer"]): r for r in old if r["domain"] == "all"}
metric_cfg = json.loads((R / "metric_config.json").read_text())
result = {
    "config": {
        "n": 450,
        "layers": 28,
        "features": 3072,
        "position": "Last nonpadding prompt token; block output before following norm; block 28 before final RMSNorm",
        "dataset": "450 fixed MMLU questions, 50 per subject across 9 subjects",
        "choice_ids": choices,
        "units": "Natural logarithms (nats) for KL and JSD",
        "nmse": "Sum paired squared displacement / sum dense squared activation, computed per layer then arithmetic mean across 28 layers",
        "mmd": "RBF MMD squared V-statistic; per-layer bandwidth from dense validation; descriptive, not a significance test",
        "svcca": "Uncapped SVCCA: each centered representation independently reduced to >=99% variance; mean canonical correlation. Also report previous cap-50 variant. Same-sample descriptive statistic; large retained ranks can inflate correlation.",
        "histogram": "140 common bins per layer, bounds at dense validation pooled signed quantiles 0.0025 and 0.9975; counts divided by ALL scalar entries and bin width; omitted probability mass recorded. No per-model normalization.",
        "tail": "P(abs(activation)>threshold), all scalar entries, common logarithmic grid; zeros reported separately",
        "channels": "Dense-validation highest-variance channel and median-variance channel selected independently of pruned data; raw signed activations across 450 examples",
        "pc": "One common PC1 from centered dense validation; same mean and direction applied to all three models",
        "input_id_sha256": hashlib.sha256(
            json.dumps(ids["dense"], sort_keys=True).encode()
        ).hexdigest(),
    },
    "layers": [],
    "output": {},
}


def geom(X):
    """Summarize the geometry of a hidden-state matrix."""
    Z = X - X.mean(0)
    G = Z @ Z.T
    e, U = eigh(G)
    idx = np.argsort(e)[::-1]
    e = np.maximum(e[idx], 0)
    U = U[:, idx]
    k = int(np.searchsorted(np.cumsum(e) / e.sum(), 0.99) + 1)
    return G, U, k, float(e[:k].sum() / e.sum())


for l in range(28):
    Xs = {t: np.asarray(H[t][:, l], dtype=np.float64) for t in tags}
    vs = np.asarray(V[:, l], dtype=np.float64)
    lo, hi = np.quantile(vs, [0.0025, 0.9975])
    edges = np.linspace(lo, hi, 141)
    vv = vs.var(0)
    order = np.argsort(vv, kind="stable")
    channels = [int(order[-1]), int(order[len(order) // 2])]
    z = vs - vs.mean(0)
    e, u = eigh(z @ z.T, subset_by_index=[len(z) - 1, len(z) - 1])
    pc = z.T @ u[:, 0] / np.sqrt(e[0])
    pc = pc * (1 if pc[np.argmax(np.abs(pc))] >= 0 else -1)
    maximum = max(float(np.abs(x).max()) for x in Xs.values())
    minimum = min(float(np.abs(x[x != 0]).min()) for x in Xs.values())
    thr = np.geomspace(minimum, maximum, 240)
    geo = {t: geom(x) for t, x in Xs.items()}
    D = Xs["dense"]
    Gd, Ud, kd, ed = geo["dense"]
    s2 = metric_cfg["sigma2_by_layer"][l]
    item = {
        "layer": l + 1,
        "hist_edges": edges.tolist(),
        "tail_thresholds": thr.tolist(),
        "selected_channels": channels,
        "pc1_validation_explained": float(e[0] / np.square(z).sum()),
        "models": {},
    }
    for t, x in Xs.items():
        norms = np.linalg.norm(x, axis=1)
        var = x.var(0)
        flat = x.ravel()
        ab = np.sort(np.abs(flat))
        counts = np.histogram(flat, bins=edges)[0]
        G, U, k, energy = geo[t]
        cka = float(np.sum(Gd * G) / np.sqrt(np.sum(Gd * Gd) * np.sum(G * G)))
        nmse = float(np.square(x - D).sum() / np.square(D).sum())
        Kd = D @ D.T
        K = x @ x.T
        cross = D @ x.T
        dd = np.maximum(np.diag(Kd)[:, None] + np.diag(Kd)[None, :] - 2 * Kd, 0)
        pp = np.maximum(np.diag(K)[:, None] + np.diag(K)[None, :] - 2 * K, 0)
        dp = np.maximum(np.diag(Kd)[:, None] + np.diag(K)[None, :] - 2 * cross, 0)
        mmd = float(
            (
                np.exp(-dd / (2 * s2))
                + np.exp(-pp / (2 * s2))
                - np.exp(-dp / (2 * s2))
                - np.exp(-dp.T / (2 * s2))
            ).mean()
        )
        sv = float(np.clip(svdvals(Ud[:, :kd].T @ U[:, :k]), 0, 1).mean())
        sv50 = float(
            np.clip(svdvals(Ud[:, : min(kd, 50)].T @ U[:, : min(k, 50)]), 0, 1).mean()
        )
        if t == "dense":
            cka = sv = sv50 = 1.0
            nmse = mmd = 0.0
        else:
            for key, value in [
                ("linear_cka", cka),
                ("normalized_mse", nmse),
                ("mmd2_v", mmd),
            ]:
                assert np.isclose(value, old[t, l + 1][key], rtol=1e-7, atol=1e-9), (
                    t,
                    l,
                    key,
                    value,
                    old[t, l + 1][key],
                )
        item["models"][t] = {
            "mean_norm": float(norms.mean()),
            "mean_channel_variance": float(var.mean()),
            "nmse": nmse,
            "one_minus_cka": 1 - cka,
            "mmd2": mmd,
            "one_minus_svcca99": 1 - sv,
            "one_minus_svcca50": 1 - sv50,
            "svcca99_components": k,
            "svcca99_retained_variance": energy,
            "hist_counts": counts.tolist(),
            "hist_excluded_fraction": float(1 - counts.sum() / flat.size),
            "scalar_n": int(flat.size),
            "signed_quantiles": np.quantile(
                flat, [0, 0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999, 1]
            ).tolist(),
            "exact_zero_fraction": float(np.mean(flat == 0)),
            "tail_survival": (
                (len(ab) - np.searchsorted(ab, thr, side="right")) / len(ab)
            ).tolist(),
            "sorted_norms": np.sort(norms).tolist(),
            "sorted_pc1": np.sort((x - vs.mean(0)) @ pc).tolist(),
            "sorted_channels": [np.sort(x[:, c]).tolist() for c in channels],
        }
    result["layers"].append(item)
    print("ACTIVATION_LAYER", l + 1, flush=True)
LP = {t: np.load(R / t / "test_logp.npy", mmap_mode="r") for t in tags}
DLP = LP["dense"]
for t in tags:
    kl = []
    js = []
    for i in range(len(DLP)):
        a = np.asarray(DLP[i], dtype=np.float64)
        b = np.asarray(LP[t][i], dtype=np.float64)
        kl.append(float(np.sum(np.exp(a) * (a - b))))
        la = a[choices] - logsumexp(a[choices])
        lb = b[choices] - logsumexp(b[choices])
        lm = np.logaddexp(la, lb) - np.log(2.0)
        js.append(
            float(
                0.5 * (np.sum(np.exp(la) * (la - lm)) + np.sum(np.exp(lb) * (lb - lm)))
            )
        )
    result["output"][t] = {
        "output_kl": float(np.mean(kl)),
        "option_jsd": float(np.mean(js)),
        "per_question_kl": kl,
        "per_question_option_jsd": js,
    }
assert all(0 <= r["option_jsd"] <= np.log(2) + 1e-9 for r in result["output"].values())
O = R / "activation_distributions"
O.mkdir(exist_ok=True)
(O / "activation_summary.json").write_text(
    json.dumps(result, separators=(",", ":"), allow_nan=False)
)
print("ACTIVATION_DISTRIBUTIONS_COMPLETE", flush=True)
