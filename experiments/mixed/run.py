"""Matched Wiki/Mixed recovery factorial; no pruning rerun and no output KD."""

import fcntl
import math
import os
import sys
import time
import traceback

import numpy as np
import torch

import shared.core as core
import shared.evaluate as ev
from experiments.mixed.prepare_mixed import CFG, OLD, prepare
from shared.core import (
    Capture,
    base,
    ce,
    cleanup,
    hidden,
    load,
    lora_model,
    model,
    penalty,
    positions,
    stats_for,
    status,
)
from shared.paths import ROOT, dump, read, sha, source_hashes
from shared.recovery import train_one, verify_steps

GROUPS = CFG["groups"]


def freeze():
    """Save the data and source fingerprints for the matched recovery runs."""
    frozen_sources = source_hashes()
    files = {
        "prepared.json": sha(ROOT / "prepared.json"),
        "P0.pt": sha(ROOT / "artifacts/P0.pt"),
        "stats.pt": sha(ROOT / "artifacts/stats.pt"),
        "fisher_Flm.pt": sha(ROOT / "artifacts/fisher_Flm.pt"),
    }
    for split in ["Wiki", "Mixed", "validation"]:
        files[f"ref_{split}.pt"] = sha(ROOT / f"artifacts/ref_{split}.pt")
    contract = {
        "config": CFG,
        "source_hashes": frozen_sources,
        "frozen_hashes": files,
        "old_evaluation_protocol": read(OLD / "protocol.json"),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path = ROOT / "protocol.json"
    if path.exists():
        before = read(path)
        assert (
            before["config"] == CFG
            and before["source_hashes"] == frozen_sources
            and before["frozen_hashes"] == files
        ), "Frozen protocol mismatch; preserve evidence and audit before resuming"
    else:
        dump(path, contract)
    return sha(path)


def scales_and_smoke(data, p0):
    """Calibrate shared penalty scales on WikiText and check P0 outputs."""
    dest = ROOT / "audit/smoke.json"
    if dest.exists():
        return read(ROOT / "scales.json")
    status("gradient_and_reference_checks")
    m = lora_model(p0, 42)
    c = Capture(m)
    refs = load(ROOT / "artifacts/ref_Wiki.pt")
    scales = {"0": 1.0}
    checks = {}
    for kind in ["KL", "MMD", "Flm"]:
        st = stats_for(kind)
        c.pos = positions(512)
        loss, _ = ce(m, torch.tensor([data["Wiki"][0]], device="cuda"))
        cur = c.tensor()
        ref = refs[:1].cuda()
        r = penalty(cur, ref, kind, st)
        zero = penalty(ref, ref, kind, st)
        assert abs(float(zero)) < 1e-6 and torch.isfinite(r) and float(r) > 0
        scales[kind] = float(loss) / max(float(r), 1e-6)
        r.backward()
        gn = sum(
            float(p.grad.float().square().sum())
            for p in m.parameters()
            if p.grad is not None
        )
        assert math.isfinite(gn) and gn > 0
        checks[kind] = {
            "dense_self": float(zero),
            "initial_ce": float(loss),
            "raw_penalty": float(r),
            "penalty_gradient_sqnorm": gn,
            "scale": scales[kind],
        }
        m.zero_grad(set_to_none=True)
        c.values.clear()
        del cur, r, loss
    c.close()
    c.values.clear()
    # Verify original fixed P0 output on stored MMLU examples before any updates.
    with torch.no_grad():
        oldrows = {r["id"]: r for r in ev.records(OLD / "results/P0/mmlu.jsonl")}
        batch = data["mmlu"][:16]
        ids, am = ev.padded(batch)
        h = hidden(m, ids, am)
        pred = base(m).lm_head(h[:, -1])[:, data["choice_ids"]].argmax(-1).tolist()
        assert all(p == oldrows[r["id"]]["prediction"] for p, r in zip(pred, batch))
    del c, m, refs
    cleanup()
    # Dense cache must match the actual training input/position/layout.
    m = model()
    c = Capture(m)
    refs = load(ROOT / "artifacts/ref_Mixed.pt")
    c.pos = positions(512)
    with torch.no_grad():
        hidden(m, torch.tensor([data["Mixed"][0]], device="cuda"))
        assert torch.equal(c.tensor().cpu(), refs[:1])
    del c, m, refs
    cleanup()
    dump(ROOT / "scales.json", scales)
    dump(
        dest,
        {
            "checks": checks,
            "P0_mmlu_predictions_matched": 16,
            "dense_mixed_cache_bitwise_match": True,
        },
    )
    return scales


def summary():
    """Summarize the completed evaluations."""
    groups = {}
    for name in ["Dense", "P0"] + GROUPS:
        d = ROOT / "results" / name
        if not (d / "capabilities.json").exists():
            continue
        r = {
            "name": name,
            "complete": (d / "done.json").exists(),
            "reused": name in ["Dense", "P0"],
            "capabilities": read(d / "capabilities.json"),
        }
        if (d / "shift.json").exists():
            values = [x for rows in read(d / "shift.json").values() for x in rows]
            r["shift_all28"] = {
                k: float(np.mean([x[k] for x in values]))
                for k in [
                    "gaussian_kl",
                    "mmd2",
                    "nmse",
                    "linear_cka",
                    "mean_shift",
                    "std_shift",
                ]
            }
        groups[name] = r
    dump(
        ROOT / "summary.json",
        {
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "completed_groups": sum(
                groups.get(g, {}).get("complete", False) for g in GROUPS
            ),
            "total_groups": len(GROUPS),
            "reused_reference_groups": 2,
            "groups": groups,
            "caveat": "Single recovery seed42, fixed P0; exploratory follow-up. Old recovery results are historical, not the matched controls.",
        },
    )


def verify_final(data, protocol_hash):
    """Validate all recovery arms and unchanged Dense and P0 scores."""
    counts = {}
    baseline = {
        t: {r["id"] for r in ev.records(OLD / "results/Dense" / f"{t}.jsonl")}
        for t in ["mmlu", "wiki", "squad", "cnn", "ifeval"]
    }
    for name in GROUPS:
        d = ROOT / "results" / name
        cap = read(d / "capabilities.json")
        counts[name] = {"loss_steps": verify_steps(name, 400)["steps"]}
        for task, ids in baseline.items():
            rows = ev.records(d / f"{task}.jsonl")
            assert len(rows) == len(ids) and {r["id"] for r in rows} == ids
            agg = ev.aggregate(task, rows)
            for key, v in agg.items():
                if isinstance(v, (int, float)):
                    assert math.isfinite(v) and abs(v - cap[task][key]) < 1e-9
            counts[name][task] = len(rows)
        assert (
            cap["wiki"]["tokens"] == 288935
            and cap["ifeval"]["instruction_count"] == 317
        )
        shifts = read(d / "shift.json")
        assert set(shifts) == set(data["shift_inputs"]) and all(
            len(v) == 28 for v in shifts.values()
        )
        assert all(
            math.isfinite(r[k])
            for v in shifts.values()
            for r in v
            for k in [
                "gaussian_kl",
                "mmd2",
                "nmse",
                "linear_cka",
                "mean_shift",
                "std_shift",
            ]
        )
        ck = load(ROOT / "checkpoints" / f"{name}.pt")
        assert (
            ck["step"] == 400
            and ck["protocol_sha256"] == protocol_hash
            and all(torch.isfinite(v).all() for v in ck["parameters"].values())
        )
        del ck
    for group, files in read(ROOT / "audit/preflight.json")[
        "old_result_hashes"
    ].items():
        for f, h in files.items():
            assert sha(OLD / "results" / group / f) == h
    dump(
        ROOT / "audit/final_verification.json",
        {
            "counts": counts,
            "all_passed": True,
            "old_Dense_P0_unchanged": True,
            "protocol_sha256": protocol_hash,
        },
    )


def main():
    """Select shared penalty weights and train the two data arms."""
    data = prepare()
    protocol_hash = freeze()
    p0 = load(ROOT / "artifacts/P0.pt")
    scales = scales_and_smoke(data, p0)
    hp = ROOT / "hyperparameters.json"
    choices = read(hp) if hp.exists() else {}
    for kind in ["KL", "MMD", "Flm"]:
        if kind in choices:
            continue
        candidates = []
        for lam in CFG["lambda_grid"]:
            runs = []
            for arm in CFG["data_arms"]:
                name = f"pilot_{arm}_{kind}_{str(lam).replace('.', 'p')}"
                runs.append(
                    train_one(
                        data,
                        arm,
                        kind,
                        lam,
                        50,
                        name,
                        42,
                        scales[kind],
                        protocol_hash,
                        pilot=True,
                    )
                )
            candidates.append(
                {
                    "lambda": lam,
                    "balanced_validation_ce": float(
                        np.mean([r["validation"]["ce"] for r in runs])
                    ),
                    "runs": runs,
                }
            )
        best = min(candidates, key=lambda r: (r["balanced_validation_ce"], r["lambda"]))
        choices[kind] = {
            "lambda": best["lambda"],
            "scale": scales[kind],
            "candidates": candidates,
            "selection": CFG["shared_lambda_selection"],
        }
        dump(hp, choices)
    (ROOT / "hyperparameters.frozen").touch()
    status(
        "hyperparameters_frozen", choices={k: v["lambda"] for k, v in choices.items()}
    )
    summary()
    for s in CFG["training_seeds"]:
        for kind in CFG["penalties"]:
            for arm in CFG["data_arms"]:
                name = f"{arm}_R{kind}_s{s}"
                lam = 0 if kind == "0" else choices[kind]["lambda"]
                train_one(
                    data, arm, kind, lam, 400, name, s, scales[kind], protocol_hash
                )
                core.SEED = 42
                core.configure(kind)
                ev.LAYERS = core.DEFAULT_LAYERS
                ev.evaluate(data, name, mask=p0, adapter=ROOT / "artifacts" / name)
                summary()
    verify_final(data, protocol_hash)
    (ROOT / "complete").touch()
    status("complete", len(GROUPS), len(GROUPS))
    summary()


if __name__ == "__main__":
    lock = open(ROOT / "runner.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another mixed CE runner holds the lock")
    dump(
        ROOT / "runner_identity.json",
        {
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "session_id": os.getsid(0),
            "started_unix": time.time(),
            "cmdline": sys.argv,
        },
    )
    try:
        main()
    except BaseException as e:
        status("failed", error=repr(e), traceback=traceback.format_exc())
        raise
