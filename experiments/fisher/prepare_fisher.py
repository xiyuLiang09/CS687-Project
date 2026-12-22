"""Frozen Fisher calibration, extra dense caches, and substantive preflight checks."""

import collections
import hashlib
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

import shared.core as core
from shared.core import (
    DEFAULT_LAYERS,
    EXTRA_LAYERS,
    FISHER_LAYERS,
    SEED,
    Capture,
    FullCapture,
    Gates,
    base,
    ce,
    cleanup,
    hidden,
    load,
    model,
    penalty,
    positions,
    save,
    seed,
    status,
)
from shared.paths import (
    BASE,
    ROOT,
    P,
    dump,
    fetch_asset,
    inherit,
    read,
    result_hashes,
    sha,
    source_hashes,
)

OLD = P / "shift"
KINDS = list(FISHER_LAYERS)
UNION = sorted(set(i for ls in FISHER_LAYERS.values() for i in ls))


def preflight():
    """Verify the inherited data, checkpoints and experiment settings."""
    protocol = read(OLD / "protocol.json")
    assert sha(ROOT / "prepared.json") == protocol["data_sha256"]
    assert source_hashes() == protocol["source_hashes"]
    fetch_asset("mmlu_auxiliary_train.parquet", ROOT / "data")
    stamp = {"old_results_hashes": result_hashes(OLD, protocol["test_groups"])}
    target = ROOT / "audit/reuse_preflight.json"
    if target.exists():
        assert read(target) == stamp
    else:
        dump(target, stamp)


def prepare_task(data):
    """Select and screen the auxiliary MMLU examples for Fisher estimation."""
    target = ROOT / "task_calibration.json"
    if target.exists():
        return read(target)
    import re

    import pyarrow.parquet as pq

    f = ROOT / "data/mmlu_auxiliary_train.parquet"
    assert f.exists(), "MMLU auxiliary_train download is not complete"
    assert (
        sha(f) == "5126bb35f06c8ab7ac54be3c60ab02cf33adf8b93a79dcfeb071f53cac74efde"
    ), "MMLU source hash mismatch"
    rows = pq.read_table(f).to_pylist()
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    # Check selected MMLU questions by normalized text, plus 64-token overlap
    # against every frozen benchmark input and the held-out WikiText pool.
    norm = lambda s: " ".join(re.findall(r"\w+", s.lower()))
    testrows = pq.read_table(OLD / "data/cais_mmlu_test.parquet").to_pylist()
    testquestions = {norm(r["question"]) for r in testrows}
    sequences = (
        [r["input_ids"] for k in ["mmlu", "squad", "cnn", "ifeval"] for r in data[k]]
        + data["validation"]
        + [data["wiki_test"]]
    )
    windows = set()
    for ids in sequences:
        for j in range(len(ids) - 63):
            windows.add(
                hashlib.blake2b(
                    np.asarray(ids[j : j + 64], dtype=np.int32).tobytes(),
                    digest_size=16,
                ).digest()
            )
    rng = np.random.default_rng(SEED)
    selected = []
    rejected = collections.Counter()
    seen = set()
    for index in rng.permutation(len(rows)):
        r = rows[int(index)]
        q = norm(r["question"])
        if q in testquestions or q in seen:
            rejected["duplicate_question"] += 1
            continue
        prompt = (
            "Answer the following multiple-choice question. Respond with only the letter A, B, C, or D.\n\n"
            + r["question"]
            + "\n"
            + "\n".join(c + ". " + v for c, v in zip("ABCD", r["choices"]))
        )
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        if len(ids) > 512:
            rejected["over_512_tokens"] += 1
            continue
        if any(
            hashlib.blake2b(
                np.asarray(ids[j : j + 64], dtype=np.int32).tobytes(), digest_size=16
            ).digest()
            in windows
            for j in range(len(ids) - 63)
        ):
            rejected["heldout_64_token_overlap"] += 1
            continue
        assert len(r["choices"]) == 4 and 0 <= int(r["answer"]) < 4
        selected.append(
            {
                "id": f"mmlu:auxiliary_train:{int(index)}",
                "question": r["question"],
                "choices": r["choices"],
                "answer": int(r["answer"]),
                "input_ids": ids,
            }
        )
        seen.add(q)
        if len(selected) == 128:
            break
    assert len(selected) == 128
    out = {
        "rows": selected,
        "seed": SEED,
        "source_revision": "c30699e8356da336a370243923dbaf21066bb9fe",
        "source_url": "https://huggingface.co/datasets/cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/all/auxiliary_train-00000-of-00001.parquet",
        "source_sha256": sha(f),
        "source_rows": len(rows),
        "rejected_before_selection": dict(rejected),
        "dedup": "normalized question against full MMLU test; 64-token exact overlap against frozen benchmark inputs, validation blocks and full WikiText test; not semantic or pretraining decontamination",
    }
    dump(target, out)
    status("task_calibration_fixed", 128, 128, rejected=dict(rejected))
    return out


def reference_extra(data):
    """Cache Dense states at the additional shallow and deep blocks."""
    if (ROOT / "artifacts/reference_extra.done").exists():
        return
    t = time.time()
    m = model()
    c = Capture(m, UNION)
    default = DEFAULT_LAYERS
    for split in ["prune", "recovery", "validation"]:
        dest = ROOT / f"artifacts/ref_extra_{split}.pt"
        if dest.exists():
            continue
        original = load(ROOT / f"artifacts/ref_{split}.pt")
        values = []
        for j, row in enumerate(data[split]):
            c.pos = positions(512)
            with torch.inference_mode():
                hidden(m, torch.tensor([row], device="cuda"))
                if j < 2:
                    assert torch.equal(c.tensor(default).cpu(), original[j : j + 1]), (
                        "dense cache mismatch",
                        split,
                        j,
                    )
                values.append(c.tensor(EXTRA_LAYERS).cpu())
            if (j + 1) % 32 == 0:
                status("dense_extra_" + split, j + 1, len(data[split]))
        extra = torch.cat(values)
        assert (
            extra.shape == (len(data[split]), 7, 32, 3072)
            and torch.isfinite(extra).all()
        )
        save(dest, extra)
        del values, extra, original
    c.close()
    del c, m
    cleanup()
    dump(
        ROOT / "audit/extra_reference.json",
        {
            "seconds": time.time() - t,
            "layers_1indexed": [i + 1 for i in EXTRA_LAYERS],
            "default_cache_bitwise_rechecks": 6,
        },
    )
    (ROOT / "artifacts/reference_extra.done").touch()


def estimate(data, task):
    """Average squared activation gradients and normalize the Fisher weights."""
    if all((ROOT / f"artifacts/fisher_{k}.pt").exists() for k in KINDS):
        return
    m = model()
    embedding = base(m).model.embed_tokens.register_forward_hook(
        lambda mod, args, out: out.requires_grad_(True)
    )
    c = FullCapture(m, UNION)
    report = {}
    for estimator in ["task", "lm"]:
        needed = ["Ftask", "Fshallow", "Fdeep"] if estimator == "task" else ["Flm"]
        if all((ROOT / f"artifacts/fisher_{k}.pt").exists() for k in needed):
            continue
        layers = UNION if estimator == "task" else DEFAULT_LAYERS
        checkpoint = ROOT / f"checkpoints/fisher_estimate_{estimator}.pt"
        state = (
            load(checkpoint)
            if checkpoint.exists()
            else {
                "count": 0,
                "sum": torch.zeros(len(layers), 3072, dtype=torch.float32),
                "loss_sum": 0.0,
            }
        )
        t = time.time()
        start = state["count"]
        torch.cuda.reset_peak_memory_stats()
        for j in range(start, 128):
            c.values.clear()
            row = (
                task["rows"][j]
                if estimator == "task"
                else {"input_ids": data["prune"][j]}
            )
            ids = torch.tensor([row["input_ids"]], device="cuda")
            if estimator == "task":
                h = hidden(m, ids)
                logits = base(m).lm_head(h[:, -1]).float()[:, data["choice_ids"]]
                loss = F.cross_entropy(
                    logits, torch.tensor([row["answer"]], device="cuda")
                )
            else:
                loss, _ = ce(m, ids)
            grads = torch.autograd.grad(loss, [c.values[i] for i in layers])
            for k, g in enumerate(grads):
                selected = (
                    g[:, -1:, :] if estimator == "task" else g[:, positions(512), :]
                )
                state["sum"][k] += (
                    selected.float().square().mean(dim=(0, 1)).detach().cpu()
                )
            state["count"] = j + 1
            state["loss_sum"] += float(loss.detach())
            assert all(p.grad is None and not p.requires_grad for p in m.parameters())
            del grads, loss
            c.values.clear()
            if estimator == "task":
                del h, logits
            if (j + 1) % 16 == 0:
                save(checkpoint, state)
                status(
                    "estimate_fisher_" + estimator,
                    j + 1,
                    128,
                    seconds_per_item=(time.time() - t) / (j + 1 - start),
                )
        raw = state["sum"] / 128
        assert torch.isfinite(raw).all() and (raw >= 0).all() and (raw.sum(1) > 0).all()
        for kind in needed:
            fs = raw[[layers.index(i) for i in FISHER_LAYERS[kind]]]
            mean = fs.mean(1, keepdim=True)
            normalized = fs / mean.clamp_min(1e-12)
            save(
                ROOT / f"artifacts/fisher_{kind}.pt",
                {
                    "raw": fs,
                    "normalized": normalized,
                    "layers": FISHER_LAYERS[kind],
                    "n": 128,
                    "estimator": estimator,
                    "raw_layer_means": mean.flatten(),
                    "normalized_layer_means": normalized.mean(1),
                    "formula": "mean of per-example squared hidden gradients; LM also mean over 32 fixed positions; FP32 square and accumulation",
                },
            )
        report[estimator] = {
            "seconds_this_invocation": time.time() - t,
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
            "n": 128,
            "mean_calibration_ce": state["loss_sum"] / 128,
            "raw_layer_means": raw.mean(1).tolist(),
            "layers_1indexed": [i + 1 for i in layers],
        }
    c.close()
    embedding.remove()
    del m, c
    cleanup()
    dump(ROOT / "audit/fisher_estimation.json", report)


def smoke(data):
    """Verify numerical consistency before launching the full experiment."""
    target = ROOT / "audit/fisher_smoke.json"
    if target.exists():
        return
    result = {}
    scores = load(ROOT / "artifacts/taylor.pt")
    p0 = load(ROOT / "artifacts/P0.pt")
    for stage in ["P", "R"]:
        seed()
        m = model(mask=p0 if stage == "R" else None)
        if stage == "P":
            g = Gates(m, scores)
            params = list(g.params)
        else:
            from peft import LoraConfig, get_peft_model

            m = get_peft_model(
                m,
                LoraConfig(
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.0,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=[
                        "q_proj",
                        "v_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                ),
            )
            params = [p for p in m.parameters() if p.requires_grad]
        for kind in KINDS:
            core.configure(kind)
            c = Capture(m)
            split = "prune" if stage == "P" else "recovery"
            refs = core.training_refs(split, kind)
            weights = load(ROOT / f"artifacts/fisher_{kind}.pt")["normalized"].cuda()
            stats = {"fisher": weights}
            y = refs[:1].cuda().float()
            x = y.detach().clone().requires_grad_(True)
            zero = penalty(x, y, kind, stats)
            assert float(zero) == 0
            probe = penalty(x + 0.125, y, kind, stats)
            probe.backward()
            assert probe > 0 and x.grad.norm() > 0
            for p in params:
                p.grad = None
            c.pos = positions(512)
            loss, _ = ce(m, torch.tensor([data[split][0]], device="cuda"))
            reg = penalty(c.tensor(), refs[:1].cuda(), kind, stats)
            reg.backward()
            grad = (
                sum(
                    float(p.grad.float().square().sum())
                    for p in params
                    if p.grad is not None
                )
                ** 0.5
            )
            assert (
                math.isfinite(float(reg))
                and reg > 0
                and math.isfinite(grad)
                and grad > 0
            ), (stage, kind, reg, grad)
            result[stage + kind] = {
                "initial_ce": float(loss.detach()),
                "initial_penalty": float(reg.detach()),
                "penalty_only_gradient_norm": grad,
                "self_penalty": float(zero),
                "perturbation_penalty": float(probe.detach()),
                "weight_means": weights.mean(1).tolist(),
            }
            c.close()
            del c, refs, x, y, zero, probe, reg, loss
            cleanup()
        if stage == "P":
            g.close()
            del g
        del m, params
        cleanup()
    core.configure("0")
    dump(target, result)
    status("fisher_smoke_passed", 8, 8)


def replay_control(data):
    """Recheck P0 predictions on previously scored questions."""
    target = ROOT / "audit/control_replay.json"
    if target.exists():
        return
    import shared.evaluate as ev

    core.configure("0")
    m = model(mask=load(ROOT / "artifacts/P0.pt"))
    rows = sorted(data["mmlu"], key=lambda r: (len(r["input_ids"]), r["id"]))[:16]
    old = {r["id"]: r for r in ev.records(OLD / "results/P0/mmlu.jsonl")}
    predictions = []
    with torch.inference_mode():
        for offset in [0, 8]:
            batch = rows[offset : offset + 8]
            ids, am = ev.padded(batch)
            h = hidden(m, ids, am)
            pred = base(m).lm_head(h[:, -1])[:, data["choice_ids"]].argmax(-1).tolist()
            for row, p in zip(batch, pred):
                assert p == old[row["id"]]["prediction"]
                predictions.append({"id": row["id"], "prediction": p})
        loss, n = ce(m, torch.tensor([data["wiki_test"][:2048]], device="cuda"))
    oldwiki = next(
        r for r in ev.records(OLD / "results/P0/wiki.jsonl") if r["begin"] == 0
    )
    assert n == oldwiki["tokens"] and abs(float(loss) * n - oldwiki["nll"]) < 1e-6
    dump(
        target,
        {
            "mmlu_16_predictions_identical": True,
            "wiki_first_window_nll_identical": True,
            "nll": float(loss) * n,
            "tokens": n,
            "predictions": predictions,
        },
    )
    del m
    cleanup()
    status("control_replay_passed")


def prepare():
    """Verify the baseline and calibrate all four Fisher variants."""
    inherit(
        OLD,
        ["prepared.json"]
        + [
            "artifacts/" + f + ".pt"
            for f in [
                "P0",
                "taylor",
                "stats",
                "ref_prune",
                "ref_recovery",
                "ref_validation",
            ]
        ],
        read(OLD / "protocol.json")["test_groups"],
    )
    data = read(ROOT / "prepared.json")
    preflight()
    task = prepare_task(data)
    reference_extra(data)
    estimate(data, task)
    smoke(data)
    replay_control(data)
    (ROOT / "prepare.done").touch()
    status("fisher_preparation_complete")


if __name__ == "__main__":
    prepare()
