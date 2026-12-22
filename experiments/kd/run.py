"""Matched Wiki-only LoRA recovery; exact full-vocabulary teacher KL, no pruning rerun."""

import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import shared.core as core
import shared.evaluate as ev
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
from shared.paths import REPO, ROOT, P, dump, link, read, sha, source_hashes
from shared.recovery import train_one as recover
from shared.recovery import verify_steps

CFG = read(REPO / "configs/kd.json")
GROUPS = CFG["groups"]
CONTROL = P / "mixed"


def preflight():
    """Verify the inherited data, checkpoints and experiment settings."""
    (ROOT / "audit").mkdir(exist_ok=True)
    assert (CONTROL / "complete").exists(), "Control experiment incomplete"
    assert shutil.disk_usage(ROOT).free >= CFG["disk_min_free_gib"] * 2**30, (
        "Insufficient disk space"
    )
    link(CONTROL / "prepared.json", ROOT / "prepared.json")
    for name in [
        "P0.pt",
        "stats.pt",
        "fisher_Flm.pt",
        "ref_Wiki.pt",
        "ref_validation.pt",
    ]:
        link(CONTROL / "artifacts" / name, ROOT / "artifacts" / name)
    for name in ["Dense", "P0"] + [f"Wiki_R{k}_s42" for k in CFG["penalties"]]:
        link(CONTROL / "results" / name, ROOT / "results" / name)
    oldproto = read(CONTROL / "protocol.json")
    assert oldproto["source_hashes"] == source_hashes()
    CFG["original_protocol_sha256"] = sha(CONTROL / "protocol.json")
    CFG["hyperparameters"] = {}
    frozen = {}
    for name, expected in oldproto["frozen_hashes"].items():
        if name == "ref_Mixed.pt":
            continue
        p = ROOT / name if name == "prepared.json" else ROOT / "artifacts" / name
        frozen[name] = sha(p)
        assert frozen[name] == expected, (name, "Changed frozen asset")
    original = read(CONTROL / "audit/preflight.json")
    model_hashes = {}
    for name, expected in original["model_hashes"].items():
        model_hashes[name] = sha(core.BASE / name)
        assert model_hashes[name] == expected, name
    data = read(ROOT / "prepared.json")
    assert len(data["Wiki"]) == 1024 and len(data["validation"]) == 128
    order = data["orders"]["42"]["Wiki"]
    assert len(order) == 800 and len(set(order)) == 800
    assert all(len(row) == 512 for row in data["Wiki"] + data["validation"])
    controls = {}
    for kind in CFG["penalties"]:
        name = f"Wiki_R{kind}_s42"
        d = read(CONTROL / "artifacts" / f"{name}.done.json")
        assert d["steps"] == 400 and d["seed"] == 42 and d["arm"] == "Wiki"
        assert d["kind"] == kind
        CFG["hyperparameters"][kind] = {"lambda": d["lambda"], "scale": d["scale"]}
        controls[name] = {
            p.name: sha(p)
            for p in (CONTROL / "results" / name).iterdir()
            if p.suffix in [".json", ".jsonl"]
        }
    refs = {
        g: {
            p.name: sha(p)
            for p in (CONTROL / "results" / g).iterdir()
            if p.suffix in [".json", ".jsonl"]
        }
        for g in ["Dense", "P0"]
    }
    import importlib.metadata

    versions = {k: importlib.metadata.version(k) for k in original["versions"]}
    assert versions == original["versions"], (versions, original["versions"])
    result = {
        "frozen_hashes": frozen,
        "model_hashes": model_hashes,
        "control_result_hashes": controls,
        "reference_result_hashes": refs,
        "versions": versions,
        "wiki_order_sha256": hashlib.sha256(json.dumps(order).encode()).hexdigest(),
        "source_hashes": source_hashes(),
        "config": CFG,
    }
    dest = ROOT / "protocol.json"
    if dest.exists():
        assert read(dest) == result, "Frozen protocol changed: audit before resuming"
    else:
        dump(dest, result)
    dump(
        ROOT / "audit/preflight.json",
        {
            "passed": True,
            "unix_time": time.time(),
            "disk_free_bytes": shutil.disk_usage(ROOT).free,
            "gpu": subprocess.getoutput(
                "nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader"
            ),
            "control_groups": list(controls),
        },
    )
    return data, sha(dest)


def ce_kd(m, teacher_hidden, ids, beta):
    """Compute hard-target CE and temperature-scaled full-vocabulary KL."""
    if beta == 0:
        c, n = ce(m, ids)
        return c, c * 0, n
    assert teacher_hidden is not None
    hs = hidden(m, ids)
    ht = teacher_hidden
    T = CFG["temperature"]
    n = ids.shape[0] * (ids.shape[1] - 1)
    ce_sum = torch.zeros((), device=ids.device)
    kd_sum = ce_sum
    for j in range(0, ids.shape[1] - 1, CFG["kd_chunk_tokens"]):
        e = min(j + CFG["kd_chunk_tokens"], ids.shape[1] - 1)
        target = ids[:, j + 1 : e + 1]

        def piece(s, t, y):
            """Compute summed CE and teacher KL for one chunk of positions."""
            z = base(m).lm_head(s).float()
            c = F.cross_entropy(
                z.reshape(-1, z.shape[-1]), y.reshape(-1), reduction="sum"
            )
            with torch.no_grad():
                qlog = F.log_softmax(base(m).lm_head(t).float() / T, dim=-1)
            k = (
                F.kl_div(
                    F.log_softmax(z / T, dim=-1), qlog, reduction="sum", log_target=True
                )
                * T
                * T
            )
            return c, k

        c, k = checkpoint(
            piece,
            hs[:, j:e],
            ht[:, j:e],
            target,
            use_reentrant=False,
            preserve_rng_state=False,
        )
        ce_sum = ce_sum + c
        kd_sum = kd_sum + k
    return ce_sum / n, kd_sum / n, n


def wait_resources():
    """Wait until the configured GPU memory is available."""
    while True:
        free, total = torch.cuda.mem_get_info()
        if free >= CFG["gpu_min_free_gib_before_training"] * 2**30:
            break
        status(
            "waiting_for_gpu_memory",
            free_gib=free / 2**30,
            required_gib=CFG["gpu_min_free_gib_before_training"],
            note="Other GPU processes are not modified",
        )
        time.sleep(30)


def head_hash(m):
    """Fingerprint the frozen output projection in row chunks."""
    h = hashlib.sha256()
    w = base(m).lm_head.weight.detach()
    for j in range(0, len(w), 2048):
        h.update(w[j : j + 2048].contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def cache_row(cache, pos):
    """Read one teacher activation batch in training order."""
    return (
        torch.from_numpy(np.array(cache[pos], copy=True))
        .view(torch.bfloat16)
        .unsqueeze(0)
        .cuda()
    )


def prepare_teacher_cache(data):
    """Cache the Dense final hidden states needed for output distillation."""
    dest = ROOT / "artifacts/dense_final_Wiki.npy"
    audit = ROOT / "audit/teacher_cache.json"
    progress = ROOT / "audit/teacher_cache_progress.json"
    order = data["orders"]["42"]["Wiki"]
    key = hashlib.sha256(json.dumps(order).encode()).hexdigest()
    if audit.exists():
        a = read(audit)
        assert a["order_sha256"] == key and a["prepared_sha256"] == sha(
            ROOT / "prepared.json"
        )
        cache = np.load(dest, mmap_mode="r")
        assert cache.shape == (800, 512, 3072) and cache.dtype == np.uint16
        return cache
    # One BF16 final-hidden cache is shared by all pilots and formal groups; no teacher logits are stored.
    wait_resources()
    status("teacher_cache/loading")
    teacher = model()
    assert not any(p.requires_grad for p in teacher.parameters())
    if progress.exists():
        prog = read(progress)
        assert prog["order_sha256"] == key
        start = prog["done"]
        cache = np.load(dest, mmap_mode="r+")
    else:
        assert not dest.exists(), "Unexpected cache without progress record"
        start = 0
        cache = np.lib.format.open_memmap(
            dest, mode="w+", dtype=np.uint16, shape=(800, 512, 3072)
        )
        dump(progress, {"done": 0, "order_sha256": key})
    t = time.time()
    for pos in range(start, 800):
        with torch.no_grad():
            h = hidden(
                teacher, torch.tensor([data["Wiki"][int(order[pos])]], device="cuda")
            )
        cache[pos] = h[0].contiguous().view(torch.uint16).cpu().numpy()
        del h
        if (pos + 1) % 16 == 0 or pos == 799:
            cache.flush()
            dump(progress, {"done": pos + 1, "order_sha256": key})
            status(
                "teacher_cache",
                pos + 1,
                800,
                seconds_per_item=(time.time() - t) / (pos + 1 - start),
            )
    with torch.no_grad():
        h = hidden(teacher, torch.tensor([data["Wiki"][int(order[0])]], device="cuda"))
        assert torch.equal(h, cache_row(cache, 0))
    headsha = head_hash(teacher)
    del h, teacher, cache
    cleanup()
    dump(
        audit,
        {
            "done": 800,
            "shape": [800, 512, 3072],
            "storage": "uint16 bit pattern of unmodified BF16 final normalized hidden",
            "order_sha256": key,
            "prepared_sha256": sha(ROOT / "prepared.json"),
            "lm_head_sha256": headsha,
            "bytes": dest.stat().st_size,
            "fresh_teacher_row0_bitwise_match": True,
            "teacher_mode": "fixed_hidden_cache_exact_frozen_lm_head",
            "elapsed_seconds": time.time() - t,
        },
    )
    return np.load(dest, mmap_mode="r")


def smoke(data, cache):
    """Verify numerical consistency before launching the full experiment."""
    dest = ROOT / "audit/smoke.json"
    if dest.exists():
        return read(dest)
    wait_resources()
    status("smoke/loading_student")
    m = lora_model(load(ROOT / "artifacts/P0.pt"), 42)
    params = [p for p in m.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 17524864
    assert not any(p.requires_grad for p in base(m).lm_head.parameters())
    assert head_hash(m) == read(ROOT / "audit/teacher_cache.json")["lm_head_sha256"]
    ids = torch.tensor(
        [data["Wiki"][int(data["orders"]["42"]["Wiki"][0])]], device="cuda"
    )
    ht = cache_row(cache, 0)
    # Exact equivalence is checked with deterministic math attention; actual training keeps the original backend.
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        c0, n = ce(m, ids)
        c0.backward()
        g0 = [p.grad.detach().float().cpu().clone() for p in params]
        v0 = float(c0)
        m.zero_grad(set_to_none=True)
        del c0
        c1, k0, n1 = ce_kd(m, None, ids, 0)
        c1.backward()
        assert n == n1 == 511 and float(c1) == v0
        assert all(torch.equal(a, p.grad.float().cpu()) for a, p in zip(g0, params))
        m.zero_grad(set_to_none=True)
        del g0, c1, k0
    c0, n = ce(m, ids)
    v0 = float(c0)
    del c0
    torch.cuda.reset_peak_memory_stats()
    capture = Capture(m)
    capture.pos = positions(512)
    c, k, n = ce_kd(m, ht, ids, 0.25)
    assert abs(float(c) - v0) < 1e-5 and torch.isfinite(k) and float(k) >= -1e-6
    idx = int(data["orders"]["42"]["Wiki"][0])
    ref = load(ROOT / "artifacts/ref_Wiki.pt")[idx : idx + 1].cuda()
    reg = penalty(capture.tensor(), ref, "KL", stats_for("KL"))
    hp = CFG["hyperparameters"]["KL"]
    gkd = torch.autograd.grad(k, params, retain_graph=True, allow_unused=True)
    kd_gn_sq = sum(float(g.float().square().sum()) for g in gkd if g is not None)
    assert math.isfinite(kd_gn_sq) and kd_gn_sq > 0
    del gkd
    loss = c + hp["lambda"] * hp["scale"] * reg + 0.25 * k
    loss.backward()
    gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    assert math.isfinite(gn) and gn > 0
    with torch.no_grad():
        z = base(m).lm_head(ht[:, :4]).float() / CFG["temperature"]
        logq = F.log_softmax(z, -1)
        self_kd = float(F.kl_div(logq, logq, reduction="sum", log_target=True))
        assert abs(self_kd) < 1e-6
    result = {
        "zero_beta_matches_original_ce_and_gradients": True,
        "exact_gradient_check_backend": "MATH only during equivalence check; training backend unchanged",
        "ce_matches_original_tolerance": 1e-5,
        "initial_ce": float(c),
        "initial_kd": float(k),
        "initial_hidden_KL": float(reg),
        "full_backward_grad_norm": gn,
        "kd_gradient_sqnorm": kd_gn_sq,
        "teacher_reference_requires_grad": ht.requires_grad,
        "frozen_head_bitwise_hash_match": True,
        "dense_self_kd": self_kd,
        "target_count": n,
        "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
        "teacher_mode": "fixed_hidden_cache_exact_frozen_lm_head",
        "chunk_tokens": CFG["kd_chunk_tokens"],
    }
    capture.close()
    capture.values.clear()
    del m, params, capture, ids, ht, ref, c, k, reg, loss, z, logq
    cleanup()
    dump(dest, result)
    status("smoke_passed", **result)
    return result


def train_one(data, kind, beta, steps, name, protocol_hash, cache, pilot=False):
    """Reuse the WikiText schedule and add the cached teacher term only here."""

    def distill(model, ids, pos):
        """Fetch the teacher state for this occurrence in the frozen training order."""
        return ce_kd(model, cache_row(cache, pos) if beta > 0 else None, ids, beta)

    if not (ROOT / "artifacts" / f"{name}.done.json").exists():
        assert shutil.disk_usage(ROOT).free > 3 * 2**30
        wait_resources()
    hp = CFG["hyperparameters"][kind]
    return recover(
        data,
        "Wiki",
        kind,
        hp["lambda"],
        steps,
        name,
        42,
        hp["scale"],
        protocol_hash,
        pilot,
        distill=distill,
        beta=beta,
        temperature=CFG["temperature"],
    )


def summary():
    """Summarize the completed evaluations."""
    groups = {}
    for name in ["Dense", "P0"] + [f"Wiki_R{k}_s42" for k in CFG["penalties"]] + GROUPS:
        folder = ROOT / "results" / name
        if not (folder / "capabilities.json").exists():
            continue
        row = {
            "name": name,
            "complete": (folder / "done.json").exists(),
            "reused": name not in GROUPS,
            "capabilities": read(folder / "capabilities.json"),
        }
        if (folder / "shift.json").exists():
            values = [r for v in read(folder / "shift.json").values() for r in v]
            row["shift_all28"] = {
                k: float(np.mean([r[k] for r in values]))
                for k in [
                    "gaussian_kl",
                    "mmd2",
                    "nmse",
                    "linear_cka",
                    "mean_shift",
                    "std_shift",
                ]
            }
        groups[name] = row
    dump(
        ROOT / "summary.json",
        {
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "completed_groups": sum(
                groups.get(g, {}).get("complete", False) for g in GROUPS
            ),
            "total_groups": 4,
            "reused_groups": 6,
            "groups": groups,
        },
    )


def final_verify(data, protocol_hash):
    """Verify final evaluations and recheck the matched control files."""
    counts = {}
    expected = {"mmlu": 1140, "wiki": 562, "squad": 300, "cnn": 150, "ifeval": 200}
    for name in GROUPS:
        folder = ROOT / "results" / name
        cap = read(folder / "capabilities.json")
        counts[name] = {"steps": verify_steps(name, 400, True)}
        for task, n in expected.items():
            rows = ev.records(folder / f"{task}.jsonl")
            old = [
                json.loads(line)
                for line in (CONTROL / "results/Wiki_R0_s42" / f"{task}.jsonl")
                .read_text()
                .splitlines()
                if line.strip()
            ]
            assert len(rows) == n and {r["id"] for r in rows} == {r["id"] for r in old}
            agg = ev.aggregate(task, rows)
            for k, v in agg.items():
                if isinstance(v, (int, float)):
                    assert math.isfinite(v) and abs(v - cap[task][k]) < 1e-9
            counts[name][task] = n
        assert (
            cap["wiki"]["tokens"] == 288935
            and cap["ifeval"]["instruction_count"] == 317
        )
        shifts = read(folder / "shift.json")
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
    for name in pilot_names():
        verify_steps(name, 50, True)
    proto = read(ROOT / "protocol.json")
    for section in ["control_result_hashes", "reference_result_hashes"]:
        for name, files in proto[section].items():
            for f, h in files.items():
                assert sha(CONTROL / "results" / name / f) == h
    dump(
        ROOT / "audit/final_verification.json",
        {
            "passed": True,
            "counts": counts,
            "logged_steps": 1800,
            "controls_unchanged": True,
        },
    )


def pilot_names():
    """List the beta pilot identifiers in grid order."""
    return ["pilot_KD_beta_" + str(b).replace(".", "p") for b in CFG["beta_grid"]]


def main():
    """Select one positive beta and evaluate the four distilled WikiText arms."""
    status("preflight")
    data, protocol_hash = preflight()
    summary()
    cache = prepare_teacher_cache(data)
    smoke(data, cache)
    hpfile = ROOT / "kd_hyperparameters.json"
    if not hpfile.exists():
        results = [
            train_one(data, "0", b, 50, n, protocol_hash, cache, pilot=True)
            for b, n in zip(CFG["beta_grid"], pilot_names())
        ]
        best = min(
            [r for r in results if r["beta"] > 0],
            key=lambda r: (r["validation"]["ce"], r["beta"]),
        )
        zero = next(r for r in results if r["beta"] == 0)
        dump(
            hpfile,
            {
                "beta": best["beta"],
                "temperature": CFG["temperature"],
                "selection": CFG["beta_selection"],
                "zero_beta_validation_ce": zero["validation"]["ce"],
                "selected_validation_ce": best["validation"]["ce"],
                "zero_beta_better_than_all_positive": zero["validation"]["ce"]
                < best["validation"]["ce"],
                "candidates": results,
            },
        )
    beta = read(hpfile)["beta"]
    status("kd_hyperparameters_frozen", beta=beta, temperature=CFG["temperature"])
    for kind, name in zip(CFG["penalties"], GROUPS):
        train_one(data, kind, beta, 400, name, protocol_hash, cache)
        core.SEED = 42
        core.configure(kind)
        ev.LAYERS = core.DEFAULT_LAYERS
        ev.evaluate(
            data,
            name,
            mask=load(ROOT / "artifacts/P0.pt"),
            adapter=ROOT / "artifacts" / name,
        )
        summary()
    final_verify(data, protocol_hash)
    (ROOT / "complete").touch()
    status("complete", 4, 4)
    summary()


if __name__ == "__main__":
    lock = open(ROOT / "runner.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another output KD runner holds the lock")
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
