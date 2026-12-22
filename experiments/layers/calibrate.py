import math
import time

import torch
import torch.nn.functional as F

from shared.core import (
    DEFAULT_LAYERS,
    EXTRA_LAYERS,
    FISHER_LAYERS,
    Capture,
    FullCapture,
    base,
    cleanup,
    hidden,
    load,
    model,
    positions,
    save,
    status,
)
from shared.paths import REPO, ROOT, P, dump, read, sha

OLD = P / "fisher"
C = read(REPO / "configs/layers.json")
NEW = {k: [i - 1 for i in v] for k, v in C["layers"].items()}
OLDLAY = sorted(set(DEFAULT_LAYERS + EXTRA_LAYERS))
UNION = sorted(set(OLDLAY + [i for v in NEW.values() for i in v]))
MIDDLE = [i for i in UNION if i not in OLDLAY]
assert MIDDLE == [7, 9, 11, 14, 16, 18]
FISHER_LAYERS.update(NEW)


def estimate(data):
    """Average squared activation gradients and normalize the Fisher weights."""
    path = ROOT / "audit/calibration.json"
    if path.exists() and read(path).get("fresh_verified"):
        return
    t = time.time()
    task = read(ROOT / "task_calibration.json")["rows"]
    assert len(task) == 128
    m = model()
    embedding = base(m).model.embed_tokens.register_forward_hook(
        lambda mod, args, out: out.requires_grad_(True)
    )
    c = FullCapture(m, UNION)
    total_ce = 0.0
    acc = torch.zeros(len(UNION), 3072, dtype=torch.float32)
    for j, row in enumerate(task):
        c.values.clear()
        ids = torch.tensor([row["input_ids"]], device="cuda")
        h = hidden(m, ids)
        logits = base(m).lm_head(h[:, -1]).float()[:, data["choice_ids"]]
        loss = F.cross_entropy(logits, torch.tensor([row["answer"]], device="cuda"))
        total_ce += float(loss.detach())
        grads = torch.autograd.grad(loss, [c.values[i] for i in UNION])
        for k, g in enumerate(grads):
            acc[k] += g[:, -1:, :].float().square().mean(dim=(0, 1)).detach().cpu()
        assert all(p.grad is None and not p.requires_grad for p in m.parameters())
        c.values.clear()
        del grads, loss, h, logits, g
        if (j + 1) % 16 == 0:
            status("fisher_full_chain_recheck", j + 1, 128)
    c.close()
    embedding.remove()
    del c, m
    cleanup()
    raw = acc / 128
    assert torch.isfinite(raw).all() and (raw >= 0).all() and (raw.sum(1) > 0).all()
    norm = raw / raw.mean(1, keepdim=True).clamp_min(1e-12)
    checks = []
    oldweights = {}
    for oldkind in ("Ftask", "Fdeep", "Fshallow"):
        f = OLD / f"artifacts/fisher_{oldkind}.pt"
        obj = load(f)
        assert (
            obj["layers"] == FISHER_LAYERS[oldkind]
            and obj["n"] == 128
            and obj["estimator"] == "task"
        )
        for j, i in enumerate(obj["layers"]):
            k = UNION.index(i)
            ow = obj["normalized"][j]
            orr = obj["raw"][j]
            checks.append(
                dict(
                    layer=i + 1,
                    source=oldkind,
                    raw_equal=torch.equal(raw[k], orr),
                    normalized_equal=torch.equal(norm[k], ow),
                    max_abs_raw=float((raw[k] - orr).abs().max()),
                    max_abs_normalized=float((norm[k] - ow).abs().max()),
                )
            )
            checks[-1].update(
                relative_l2_pct=float(100 * (norm[k] - ow).norm() / ow.norm()),
                cosine=float(F.cosine_similarity(norm[k].double(), ow.double(), dim=0)),
            )
            oldweights[i] = ow
    ok = all(x["raw_equal"] and x["normalized_equal"] for x in checks)
    audit = dict(
        n=128,
        all_match=ok,
        checks=checks,
        seconds=time.time() - t,
        layer_order=[i + 1 for i in UNION],
        new_layers=[i + 1 for i in MIDDLE],
        calibration_sha256=sha(ROOT / "task_calibration.json"),
        raw_means=raw.mean(1).tolist(),
    )
    assert all(x["cosine"] > 0.999 and x["relative_l2_pct"] < 2.0 for x in checks), (
        checks
    )
    assert math.isclose(
        total_ce / 128,
        read(OLD / "audit/fisher_estimation.json")["task"]["mean_calibration_ce"],
        rel_tol=1e-6,
    )
    assert torch.isfinite(norm).all() and torch.allclose(
        norm.mean(1), torch.ones(len(UNION)), atol=1e-6, rtol=0
    )
    pairs = {}
    used = {}
    for kind, ls in NEW.items():
        ix = [UNION.index(i) for i in ls]
        w = norm[ix].clone()
        rs = raw[ix].clone()
        assert torch.equal(w, rs / rs.mean(1, keepdim=True).clamp_min(1e-12))
        dest = ROOT / f"artifacts/fisher_{kind}.pt"
        save(
            dest,
            dict(
                layers=ls,
                normalized=w,
                raw=rs,
                n=128,
                estimator="task",
                source="fresh_joint_17",
            ),
        )
        check = load(dest)
        assert (
            check["layers"] == ls
            and torch.equal(check["normalized"], norm[ix])
            and torch.equal(check["raw"], raw[ix])
        )
        for j, i in enumerate(ls):
            if i in used:
                assert torch.equal(used[i], w[j])
            used[i] = w[j]
        pairs[kind] = sha(dest)
    audit.update(
        fresh_verified=True,
        weight_source="fresh_joint_17",
        mean_ce=total_ce / 128,
        exact_shared_weights=True,
        sha256=pairs,
        old_comparison="diagnostic only; no old Fisher values loaded into training",
    )
    dump(path, audit)
    status("fisher_checked", len(OLDLAY), len(OLDLAY), new_layers=audit["new_layers"])


def cache_path(split):
    """Locate the cache for blocks missing from the original Fisher run."""
    return ROOT / f"artifacts/ref_middle_{split}.pt"


def prepare_middle(data):
    """Cache missing middle blocks and check the overlapping Dense states."""
    if (ROOT / "audit/middle_cache.json").exists():
        return
    m = model()
    c = Capture(m, UNION)
    t = time.time()
    for split in ["recovery", "validation"]:
        if cache_path(split).exists():
            continue
        vals = []
        old = load(OLD / f"artifacts/ref_{split}.pt")
        extra = load(OLD / f"artifacts/ref_extra_{split}.pt")
        for j, row in enumerate(data[split]):
            c.pos = positions(512)
            with torch.inference_mode():
                hidden(m, torch.tensor([row], device="cuda"))
                if j < 2:
                    assert torch.equal(
                        c.tensor(DEFAULT_LAYERS).cpu(), old[j : j + 1]
                    ), ("cache mismatch", split, j)
                    assert torch.equal(
                        c.tensor(EXTRA_LAYERS).cpu(), extra[j : j + 1]
                    ), ("extra cache mismatch", split, j)
                vals.append(c.tensor(MIDDLE).cpu())
            if (j + 1) % 64 == 0:
                status("cache_middle_" + split, j + 1, len(data[split]))
        v = torch.cat(vals)
        assert v.shape == (len(data[split]), 6, 32, 3072) and torch.isfinite(v).all()
        save(cache_path(split), v)
        del v, vals, old, extra
    c.close()
    del m, c
    cleanup()
    dump(
        ROOT / "audit/middle_cache.json",
        dict(
            seconds=time.time() - t,
            layers=[i + 1 for i in MIDDLE],
            bitwise_checks_each_split=2,
        ),
    )


def refs(split, kind):
    """Assemble four Dense references in the order specified by the layout."""
    ls = NEW[kind]
    rows = {}
    for p, indices in [
        (OLD / f"artifacts/ref_{split}.pt", DEFAULT_LAYERS),
        (OLD / f"artifacts/ref_extra_{split}.pt", EXTRA_LAYERS),
        (cache_path(split), MIDDLE),
    ]:
        if not set(indices).intersection(ls):
            continue
        z = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        rows.update({i: z[:, j] for j, i in enumerate(indices) if i in ls})
    v = torch.stack([rows[i] for i in ls], dim=1)
    assert (
        v.shape == (1024 if split == "recovery" else 64, 4, 32, 3072)
        and torch.isfinite(v).all()
    )
    return v
