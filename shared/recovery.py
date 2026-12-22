"""Matched recovery loop for the cleaned WikiText, mixed-text and output KD runs."""

import json
import math
import random
import time

import numpy as np
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict

from shared.core import (
    Capture,
    ce,
    cleanup,
    load,
    lora_model,
    penalty,
    positions,
    save,
    stats_for,
    status,
    validate_balanced,
)
from shared.evaluate import records
from shared.paths import ROOT, dump, read


def verify_steps(name, steps, distilled=False):
    """Reconstruct every pre-update loss and check for missing steps."""
    rows = [
        r
        for r in records(ROOT / "events.jsonl")
        if r.get("phase") == name and "ce" in r
    ]
    latest = {r["done"]: r for r in rows}
    assert set(latest) == set(range(1, steps + 1)), name
    fields = ["ce", "weighted_penalty", "total_loss", "lr", "gradient_norm"]
    if distilled:
        fields += ["kd", "weighted_kd"]
    for r in latest.values():
        assert all(math.isfinite(r[k]) for k in fields)
        assert abs(
            r["total_loss"] - r["ce"] - r.get("weighted_kd", 0) - r["weighted_penalty"]
        ) < (1e-7 if distilled else 1e-8)
    return {
        "steps": len(latest),
        "duplicate_records_on_resume": len(rows) - len(latest),
    }


def train_one(
    data,
    arm,
    kind,
    lam,
    steps,
    name,
    seedvalue,
    scale,
    protocol_hash,
    pilot=False,
    *,
    distill=None,
    beta=None,
    temperature=None,
):
    """Train one recovery arm from the shared P0 mask."""
    final = ROOT / "artifacts" / name
    done = final.with_suffix(".done.json")
    if done.exists():
        r = read(done)
        assert r["protocol_sha256"] == protocol_hash and r.get("beta") == beta
        return r
    status(name + "/loading", pilot=pilot)
    m = lora_model(load(ROOT / "artifacts/P0.pt"), seedvalue)
    params = [p for p in m.parameters() if p.requires_grad]
    c = Capture(m)
    st = stats_for(kind)
    refs = load(ROOT / f"artifacts/ref_{arm}.pt") if kind != "0" else None
    vr = load(ROOT / "artifacts/ref_validation.pt") if kind != "0" else None
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    ck = ROOT / "checkpoints" / f"{name}.pt"
    start = 0
    elapsed = 0.0
    if ck.exists():
        saved = load(ck)
        assert (
            saved["protocol_sha256"] == protocol_hash
            and saved.get("beta") == beta
            and saved["scale"] == scale
            and saved["lambda"] == lam
        )
        set_peft_model_state_dict(m, saved["parameters"])
        opt.load_state_dict(saved["optimizer"])
        start = saved["step"]
        elapsed = saved["elapsed_seconds"]
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        del saved
    order = data["orders"][str(seedvalue)][arm]
    assert len(order) == 800 and len(set(order)) == 800
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    last = {}
    for step in range(start, steps):
        opt.zero_grad(set_to_none=True)
        kds = []
        ces = []
        regs = []
        rate = (
            2e-4
            * min(1.0, (step + 1) / 20)
            * (0.5 + 0.5 * math.cos(math.pi * max(0, step - 20) / max(1, steps - 20)))
        )
        for pg in opt.param_groups:
            pg["lr"] = rate
        for micro in range(2):
            idx = int(order[step * 2 + micro])
            c.pos = positions(512)
            ids = torch.tensor([data[arm][idx]], device="cuda")
            if distill is None:
                loss, n = ce(m, ids)
            else:
                loss, kd, n = distill(m, ids, step * 2 + micro)
                kds.append(float(kd.detach()))
            assert n == 511
            r = (
                penalty(c.tensor(), refs[idx : idx + 1].cuda(), kind, st)
                if kind != "0"
                else loss * 0
            )
            objective = loss + lam * scale * r
            if distill is not None:
                objective = objective + beta * kd
                del kd
            objective = objective / 2
            assert torch.isfinite(objective), "Nonfinite loss"
            objective.backward()
            ces.append(float(loss.detach()))
            regs.append(float(r.detach()))
            c.values.clear()
            del loss, objective, r
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0)
        assert torch.isfinite(grad), "Nonfinite gradient"
        opt.step()
        last = {
            "ce": float(np.mean(ces)),
            "raw_penalty": float(np.mean(regs)) if kind != "0" else None,
            "gradient_norm": float(grad),
            "lr": rate,
        }
        last.update(
            weighted_penalty=lam * scale * float(np.mean(regs)),
            lambda_value=lam,
            penalty_scale=scale,
        )
        last["total_loss"] = last["ce"] + last["weighted_penalty"]
        if distill is not None:
            last.update(
                kd=float(np.mean(kds)),
                weighted_kd=beta * float(np.mean(kds)),
                beta=beta,
                temperature=temperature,
                raw_penalty=float(np.mean(regs)),
            )
            last["total_loss"] = (
                last["ce"] + last["weighted_kd"] + last["weighted_penalty"]
            )
        status(
            name,
            step + 1,
            steps,
            **last,
            pilot=pilot,
            seconds_per_step=(time.time() - t) / (step + 1 - start),
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        )
        if (step + 1) % 50 == 0 or step + 1 == steps:
            saved = {
                "parameters": {
                    k: v.cpu() for k, v in get_peft_model_state_dict(m).items()
                },
                "optimizer": opt.state_dict(),
                "step": step + 1,
                "scale": scale,
                "lambda": lam,
                "protocol_sha256": protocol_hash,
                "elapsed_seconds": elapsed + time.time() - t,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
            }
            if distill is not None:
                saved["beta"] = beta
            save(ck, saved)
            del saved
            if not pilot:
                val = validate_balanced(m, data, c, kind, st, vr)
                with open(ROOT / "logs" / f"{name}_validation.jsonl", "a") as f:
                    f.write(json.dumps({"step": step + 1, **val}) + "\n")
    val = validate_balanced(m, data, c, kind, st, vr)
    m.save_pretrained(str(final), safe_serialization=True)
    result = {
        "name": name,
        "arm": arm,
        "kind": kind,
        "seed": seedvalue,
        "steps": steps,
        "lambda": lam,
        "scale": scale,
        "validation": val,
        "last_train": last,
        "protocol_sha256": protocol_hash,
        "elapsed_training_validation_seconds": elapsed + time.time() - t,
        "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        "pilot": pilot,
        "input_tokens": steps * 2 * 512,
        "ce_target_tokens": steps * 2 * 511,
    }
    if distill is not None:
        result.update(
            beta=beta,
            temperature=temperature,
            peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9,
            kd_target_tokens=steps * 1022 if beta > 0 else 0,
        )
    result["per_step_loss_audit"] = verify_steps(name, steps, distill is not None)
    dump(done, result)
    c.close()
    del c, m, params, opt, refs, vr
    cleanup()
    return result
