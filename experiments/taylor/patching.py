"""Interchange intervention on complete prompt residuals; no cached KV states."""

import json
import time

import numpy as np
import torch

from shared.paths import BASE, dump
from shared.paths import P as ROOT
from shared.taylor import input_tensor, load, setup

setup()

R = ROOT / "results"
layers = [7, 14, 21, 28]
data = json.loads((ROOT / "data/prepared.json").read_text())
rng = np.random.default_rng(1687)
chosen = []
for subject in sorted(set(r["subject"] for r in data["test"])):
    idx = [i for i, r in enumerate(data["test"]) if r["subject"] == subject]
    chosen.extend(sorted(rng.choice(idx, 10, replace=False).tolist()))
samples = [data["test"][i] for i in chosen]
dense = load(BASE)
pruned = load(ROOT / "models/pruned_20")
for m in [dense, pruned]:
    for p in m.parameters():
        p.requires_grad_(False)
    m.config.use_cache = False
assert torch.equal(dense.model.norm.weight, pruned.model.norm.weight)
assert torch.equal(dense.lm_head.weight, pruned.lm_head.weight)


def forward(m, ids, capture=None, layer=None, replacement=None):
    """Score one prompt with optional block capture or replacement."""
    handles = []
    if capture is not None:

        def hook(k):
            """Build a hook for one decoder block."""

            def f(mod, ins, out):
                """Capture the block output for the current input."""
                capture[k] = out[0].detach().clone()

            return f

        for k in layers:
            handles.append(m.model.layers[k - 1].register_forward_hook(hook(k)))
    if replacement is not None:

        def patch(mod, ins, out):
            """Substitute the matched activation at a single block."""
            return (replacement,) + out[1:]

        handles.append(m.model.layers[layer - 1].register_forward_hook(patch))
    try:
        with torch.inference_mode():
            h = m.model(ids, use_cache=False).last_hidden_state
            lp = m.lm_head(h[:, -1]).float()[0].log_softmax(-1)
    finally:
        for h in handles:
            h.remove()
    return lp


def result(lp, gold):
    """Extract the answer statistics from the output log probabilities."""
    return {
        "nll": float(-lp[data["choice_ids"][gold]]),
        "correct": int(int(lp[data["choice_ids"]].argmax()) == gold),
    }


records = []
start = time.monotonic()
for i, r in enumerate(samples):
    ids = input_tensor(r["input_ids"])
    gold = r["answer"]
    D = {}
    P = {}
    dlp = forward(dense, ids, capture=D)
    plp = forward(pruned, ids, capture=P)
    for k in layers:
        dp = forward(pruned, ids, layer=k, replacement=D[k])
        pd = forward(dense, ids, layer=k, replacement=P[k])
        scale = D[k].float().norm(dim=-1, keepdim=True) / P[k].float().norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-8)
        norm_patch = (P[k].float() * scale).to(P[k].dtype)
        norm_lp = forward(pruned, ids, layer=k, replacement=norm_patch)
        gen = torch.Generator(device="cuda").manual_seed(687 + i * 100 + k)
        noise = torch.randn(
            P[k].shape, device="cuda", dtype=torch.float32, generator=gen
        )
        noise = (
            noise
            / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            * (D[k].float() - P[k].float()).norm(dim=-1, keepdim=True)
        )
        random_patch = (P[k].float() + noise).to(P[k].dtype)
        random_lp = forward(pruned, ids, layer=k, replacement=random_patch)
        if i == 0:
            self_lp = forward(pruned, ids, layer=k, replacement=P[k])
            assert torch.equal(self_lp, plp)
        if k == 28:
            assert torch.equal(dp, dlp)
            assert torch.equal(pd, plp)
        rec = {
            "id": r["id"],
            "domain": r["domain"],
            "layer": k,
            "dense": result(dlp, gold),
            "pruned": result(plp, gold),
            "dense_to_pruned": result(dp, gold),
            "pruned_to_dense": result(pd, gold),
            "norm_only": result(norm_lp, gold),
            "random_equal_norm": result(random_lp, gold),
            "norm_only_last_token_nmse": float(
                (norm_patch[0, -1].float() - D[k][0, -1].float()).square().sum()
                / D[k][0, -1].float().square().sum()
            ),
        }
        records.append(rec)
    if (i + 1) % 10 == 0:
        print(
            "PATCHING",
            i + 1,
            len(samples),
            "seconds",
            time.monotonic() - start,
            flush=True,
        )
dump(R / "patching_raw.json", records)


def ci(x, strata):
    """Bootstrap matched differences within subject strata."""
    x = np.array(x)
    strata = np.array(strata)
    rng = np.random.default_rng(687)
    groups = [np.where(strata == v)[0] for v in sorted(set(strata))]
    draws = np.concatenate(
        [g[rng.integers(0, len(g), (1000, len(g)))] for g in groups], axis=1
    )
    return np.quantile(x[draws].mean(1), [0.025, 0.975]).tolist()


summary = []
for k in layers:
    rr = [x for x in records if x["layer"] == k]
    row = {"layer": k, "n": len(rr)}
    for condition in [
        "dense",
        "pruned",
        "dense_to_pruned",
        "pruned_to_dense",
        "norm_only",
        "random_equal_norm",
    ]:
        row[condition] = {
            "nll": float(np.mean([x[condition]["nll"] for x in rr])),
            "accuracy": float(np.mean([x[condition]["correct"] for x in rr])),
        }
    for name, base, intervene in [
        ("rescue", "pruned", "dense_to_pruned"),
        ("norm_rescue", "pruned", "norm_only"),
        ("random_rescue", "pruned", "random_equal_norm"),
        ("injected_damage", "pruned_to_dense", "dense"),
    ]:
        effect = [x[base]["nll"] - x[intervene]["nll"] for x in rr]
        row[name] = {
            "nll_effect": float(np.mean(effect)),
            "ci95": ci(effect, [x["id"].split("/")[0] for x in rr]),
        }
    summary.append(row)
dump(
    R / "patching_summary.json",
    {
        "settings": {
            "n": len(samples),
            "layers": layers,
            "pruning": "20% FFN",
            "all_prompt_positions": True,
            "use_cache": False,
            "outcome": "same single gold answer-token NLL / candidate accuracy",
            "self_patch_controls_passed": True,
            "final_layer_positive_control_passed": True,
            "scope": "effects of substituting residual vectors on a fixed suffix; does not identify a causal effect of scalar MMD/CKA/nMSE, or an overall natural indirect effect",
            "norm_control": "per-token norm matches dense; direction remains pruned",
            "random_control": "random direction with same per-token correction norm as dense-pruned difference, one fixed seeded draw per question/layer",
        },
        "results": summary,
    },
)
