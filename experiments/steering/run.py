"""Wanda + grouped activation repair; frozen backbone, held-out evaluation."""

import os

from shared.paths import dump, read, sha

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import gc
import hashlib
import json
import math
import random
import time
import traceback
from datetime import datetime, timezone

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from shared.paths import BASE
from shared.paths import P as ROOT

OUT = ROOT / "steering"
SEED = 687
GROUPS = [list(range(i, i + 7)) for i in range(0, 28, 7)]
METHODS = ["mean", "moment", "paired", "random_mean"]
POS = torch.linspace(31, 511, 16).long()
BATCH = 4
START = time.time()
for name in ["data", "results", "repairs", "masks", "teacher", "logs"]:
    (OUT / name).mkdir(parents=True, exist_ok=True)
torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


def status(phase, **kw):
    """Record progress for the current experiment."""
    x = {
        "phase": phase,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - START,
        **kw,
    }
    dump(OUT / "status.json", x)
    print(json.dumps(x), flush=True)


def load():
    """Load the frozen Llama backbone for activation interventions."""
    t = time.time()
    m = (
        AutoModelForCausalLM.from_pretrained(
            BASE,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .cuda()
        .eval()
    )
    m.requires_grad_(False)
    m.config.use_cache = False
    assert len(m.model.layers) == 28 and m.config.hidden_size == 3072
    print("MODEL_LOADED", time.time() - t, flush=True)
    return m


def prepare():
    """Build fixed inputs and record their selection protocol."""
    dest = OUT / "data/prepared.json"
    if dest.exists():
        return read(dest)
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    choices = [tok.encode(c, add_special_tokens=False) for c in "ABCD"]
    assert all(len(x) == 1 for x in choices)
    old = [
        json.loads(s)
        for s in (ROOT / "data/mmlu_test.jsonl").read_text().splitlines()
        if s
    ]
    excluded = {r["id"] for r in old}
    subjects = sorted({r["subject"] for r in old})
    test = []
    for subject in subjects:
        for i, r in enumerate(
            pq.read_table(
                ROOT
                / "data"
                / ("cais_mmlu_" + subject + "_test-00000-of-00001.parquet")
            ).to_pylist()
        ):
            sid = subject + "/test/" + str(i)
            if sid not in excluded:
                test.append({**r, "subject": subject, "id": sid})
    val = [
        json.loads(s)
        for s in (ROOT / "data/mmlu_validation.jsonl").read_text().splitlines()
        if s
    ]

    def encode(r):
        """Format a multiple-choice prompt and tokenize it."""
        text = (
            "Answer the following multiple-choice question. Respond with only the letter A, B, C, or D.\n\n"
            + r["question"]
            + "\n"
            + "\n".join(c + ". " + v for c, v in zip("ABCD", r["choices"]))
        )
        ids = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
        )
        assert len(ids) < 2048
        return {
            "id": r["id"],
            "subject": r["subject"],
            "answer": int(r["answer"]),
            "input_ids": ids,
        }

    test = [encode(r) for r in test]
    val = [encode(r) for r in val]
    assert len(test) == 1446 and len(val) == 90
    train = tok(
        (ROOT / "data/wikitext_train.txt").read_text(), add_special_tokens=False
    )["input_ids"]
    starts = np.random.default_rng(SEED).choice(
        np.arange(0, len(train) - 511, 512), 256, replace=False
    )
    prune = [train[int(i) : int(i) + 512] for i in starts[:128]]
    repair = [train[int(i) : int(i) + 512] for i in starts[128:]]
    assert not set(starts[:128]) & set(starts[128:])
    ids = tok((ROOT / "data/wikitext_test.txt").read_text(), add_special_tokens=False)[
        "input_ids"
    ]
    ppl = [
        {"start": i, "input_ids": ids[i : i + 512]}
        for i in range(0, len(ids), 512)
        if len(ids[i : i + 512]) >= 2
    ]
    data = {
        "ppl": ppl,
        "test": test,
        "validation": val,
        "prune": prune,
        "repair": repair,
        "choice_ids": [x[0] for x in choices],
        "pad_id": tok.eos_token_id,
        "prune_starts": starts[:128].tolist(),
        "repair_starts": starts[128:].tolist(),
    }
    dump(dest, data)
    source = read(ROOT / "results/protocol.json")
    protocol = {
        "model": "Llama-3.2-3B-Instruct",
        "model_source": source["model_source"],
        "official_HF_hash_comparison": source["official_HF_hash_comparison"],
        "seed": SEED,
        "precision": "BF16 frozen model; FP32 steering and scores; FP64 fitted statistics",
        "groups_1based": [[i + 1 for i in g] for g in GROUPS],
        "methods": METHODS,
        "alpha": 1.0,
        "pruning": {
            "method": "Wanda basic unstructured; sequential across blocks; simultaneous within block",
            "ratios": [0.1, 0.2],
            "modules": "all 7 Linear modules per transformer block; embedding and lm_head excluded",
            "formula": "abs(W_ij) * sqrt(sum_calibration_tokens X_j^2 / n_sequences); stable smallest floor(ratio*input_width) per output row",
            "remaining_weights": "unchanged",
            "checkpoint": "packed boolean masks plus original dense model; no structural size reduction; each ratio independent from dense",
            "calibration": "128 disjoint WikiText-2 train blocks, 512 tokens",
        },
        "repair": {
            "calibration": "128 separate WikiText-2 train blocks, 512 tokens; 16 evenly spaced positions per block from 31 to 511 (0-based)",
            "joint_sample_count_per_layer": 2048,
            "injection": "all token positions, block output before next norm; final block before final RMSNorm",
            "fitting": "sequential inside group, account for already enabled upstream repairs; each group starts from unrepaired model",
            "mean": "a=1, b=mu_teacher-mu_student",
            "moment": "a=std_teacher/std_student clipped to [0.25,4], b=mu_teacher-a*mu_student",
            "paired": "a=cov(student,teacher)/(var_student+1e-6*mean(var_student)), clipped to [-4,4]; b=mu_teacher-a*mu_student",
            "random_mean": "fixed independent Gaussian direction per layer, same vector norm as fitted mean correction; control matched to mean method, not affine methods",
            "no_gradient_training": True,
        },
        "mmlu": {
            "n_test": 1446,
            "n_validation": 90,
            "subjects": subjects,
            "previous_450_test_ids_excluded": True,
            "zero_shot": True,
            "scoring": "same chat template and single A/B/C/D logits as prior experiment; full-vocabulary gold token NLL; no generation",
            "primary": "micro accuracy; also subject macro and per-subject",
        },
        "ppl": {
            "dataset": "WikiText-2 raw test",
            "context": 512,
            "stride": 512,
            "blocks": len(ppl),
            "predicted_tokens": sum(len(r["input_ids"]) - 1 for r in ppl),
            "weighting": "sum of NLL divided by predicted token count",
        },
        "shift": {
            "sample": "last nonpadding MMLU prompt token; paired same input",
            "locations": "all 28 block outputs, after any correction",
            "mmd": "RBF V statistic and paired U statistic; per-layer bandwidth median dense validation squared distance, frozen for all conditions",
            "cka": "centered linear kernel alignment",
            "nmse": "sum squared paired error / sum dense squared activation, no centering",
        },
        "inference_batch": BATCH,
        "configs": 35,
        "selection": "all groups and methods predefined, no test-driven strength or group tuning",
        "uncertainty": "paired bootstrap questions stratified by subject; exact McNemar p and Holm correction per ratio across 16 repair/control comparisons; one pruning/calibration seed",
        "data_sha256": sha(dest),
        "source_data_sha256": {
            f: sha(ROOT / "data" / f)
            for f in [
                "wikitext_train.txt",
                "wikitext_test.txt",
                "mmlu_validation.jsonl",
                "mmlu_test.jsonl",
            ]
        },
        "script_sha256": sha(__file__),
    }
    dump(OUT / "protocol.json", protocol)
    return data


class StopCapture(Exception):
    pass


@torch.inference_mode()
def initial(m, seqs):
    """Capture the inputs and keyword arguments of the first decoder block."""
    ids = torch.tensor(seqs, device="cuda")
    box = {}

    def capture(mod, args, kwargs):
        """Save the requested activation for later comparison."""
        box.update(kwargs)
        raise StopCapture()

    hook = m.model.layers[0].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        m.model(ids[:1], use_cache=False)
    except StopCapture:
        pass
    finally:
        hook.remove()
    assert "position_ids" in box
    return m.model.embed_tokens(ids), box


@torch.inference_mode()
def forward_block(layer, x, kw):
    """Run a single decoder block on cached inputs."""
    out = torch.empty_like(x)
    for s in range(0, len(x), BATCH):
        out[s : s + BATCH] = layer(x[s : s + BATCH], **kw)[0]
    return out


def unit_checks():
    """Check the fitted transformations on synthetic activations."""
    gen = torch.Generator().manual_seed(SEED)
    x = torch.randn(300, 8, generator=gen)
    y = 2 * x + 3
    a, b, _ = fit(x, y, "moment")
    assert torch.max(torch.abs(a * x + b - y)) < 1e-4
    a, b, _ = fit(x, y, "paired")
    assert torch.max(torch.abs(a * x + b - y)) < 2e-5
    a, b, _ = fit(x, x, "mean")
    assert torch.equal(a * x + b, x)
    w = torch.tensor([[1.0, -2.0, 3.0, 4.0], [4.0, 3.0, -2.0, 1.0]])
    v = torch.tensor([4.0, 1.0, 2.0, 3.0])
    score = w.abs() * v
    idx = torch.argsort(score, dim=1, stable=True)[:, :2]
    assert idx.tolist() == [[1, 0], [1, 3]]
    dump(
        OUT / "unit_checks.json",
        {"mean_moment_regression": True, "wanda_rowwise_selection": True},
    )


def fit(x, y, method):
    """Fit the requested feature correction on paired calibration activations."""
    x = x.double().reshape(-1, x.shape[-1])
    y = y.double().reshape(-1, y.shape[-1])
    mx = x.mean(0)
    my = y.mean(0)
    xc = x - mx
    yc = y - my
    vx = xc.square().mean(0)
    vy = yc.square().mean(0)
    cov = (xc * yc).mean(0)
    eps = max(1e-10, float(vx.mean()) * 1e-6)
    if method == "mean":
        raw = torch.ones_like(mx)
        a = raw
    elif method == "moment":
        raw = (vy / (vx + 1e-12)).sqrt()
        a = raw.clamp(0.25, 4.0)
    elif method == "paired":
        raw = cov / (vx + eps)
        a = raw.clamp(-4.0, 4.0)
    else:
        raise ValueError(method)
    b = my - a * mx
    stats = {
        "clipped_fraction": float((raw != a).double().mean()),
        "scale_min": float(a.min()),
        "scale_max": float(a.max()),
        "scale_median": float(a.median()),
        "bias_norm": float(b.norm()),
        "paired_correlation_mean": float(
            (cov / (vx * vy).clamp_min(1e-20).sqrt()).mean()
        ),
        "fit_nmse_before": float((x - y).square().sum() / y.square().sum()),
        "fit_nmse_after": float((x * a + b - y).square().sum() / y.square().sum()),
    }
    return a.float(), b.float(), stats


@torch.inference_mode()
def apply_affine(x, a, b):
    """Apply the fitted per-channel scale and offset."""
    return (x.float() * a.to(x.device) + b.to(x.device)).to(x.dtype)


def install(m, params):
    """Attach activation repair hooks at the selected layers."""
    handles = []
    for key, (a, b) in params.items():
        a = a.cuda()
        b = b.cuda()

        def hook(mod, ins, out, a=a, b=b):
            """Build a hook for one decoder block."""
            return (apply_affine(out[0], a, b),) + out[1:]

        handles.append(m.model.layers[int(key)].register_forward_hook(hook))
    return handles


@torch.inference_mode()
def teacher_cache(m, data):
    """Save the Dense calibration targets for fitting repairs."""
    target = OUT / "teacher/calibration.pt"
    if target.exists():
        return torch.load(target, weights_only=True)
    x, kw = initial(m, data["repair"])
    targets = []
    for i, layer in enumerate(m.model.layers):
        x = forward_block(layer, x, kw)
        targets.append(x[:, POS.to(x.device)].cpu())
    torch.save(targets, target)
    return targets


@torch.inference_mode()
def prune(m, data, ratio):
    """Apply Wanda masks at the given sparsity and cache the masks."""
    tag = "wanda_" + str(round(100 * ratio))
    directory = OUT / "masks" / tag
    directory.mkdir(exist_ok=True)
    record = directory / "complete.json"
    if record.exists():
        for i, layer in enumerate(m.model.layers):
            with np.load(directory / (str(i) + ".npz")) as masks:
                for name, mod in layer.named_modules():
                    if isinstance(mod, torch.nn.Linear):
                        mask = (
                            np.unpackbits(masks[name], count=mod.weight.numel())
                            .reshape(tuple(mod.weight.shape))
                            .astype(bool)
                        )
                        mod.weight[torch.from_numpy(mask).cuda()] = 0
        return read(record)
    x, kw = initial(m, data["prune"])
    log = []
    total = 0
    zero = 0
    t0 = time.time()
    for i, layer in enumerate(m.model.layers):
        modules = {
            name: mod
            for name, mod in layer.named_modules()
            if isinstance(mod, torch.nn.Linear)
        }
        assert len(modules) == 7
        sums = {
            name: torch.zeros(mod.in_features, device="cuda")
            for name, mod in modules.items()
        }
        handles = []
        for name, mod in modules.items():

            def hook(mod, ins, out, name=name):
                """Build a hook for one decoder block."""
                sums[name].add_(
                    ins[0].float().reshape(-1, ins[0].shape[-1]).square().sum(0)
                )

            handles.append(mod.register_forward_hook(hook))
        forward_block(layer, x, kw)
        for h in handles:
            h.remove()
        packed = {}
        for name, mod in modules.items():
            norm = (sums[name] / len(x)).sqrt()
            width = mod.in_features
            k = int(width * ratio)
            mask = torch.zeros_like(mod.weight, dtype=torch.bool)
            for start in range(0, mod.out_features, 256):
                w = mod.weight[start : start + 256]
                original = w.clone()
                scores = w.float().abs() * norm
                idx = torch.argsort(scores, dim=1, stable=True)[:, :k]
                mm = torch.zeros_like(w, dtype=torch.bool)
                mm.scatter_(1, idx, True)
                assert torch.all(mm.sum(1) == k)
                w[mm] = 0
                assert torch.equal(w[~mm], original[~mm])
                mask[start : start + 256] = mm
            actual = int((mod.weight == 0).sum())
            selected = int(mask.sum())
            packed[name] = np.packbits(mask.cpu().numpy().reshape(-1))
            log.append(
                {
                    "layer": i + 1,
                    "name": name,
                    "shape": list(mod.weight.shape),
                    "selected": selected,
                    "actual_zero": actual,
                    "n": mod.weight.numel(),
                    "mask_sha256": hashlib.sha256(packed[name].tobytes()).hexdigest(),
                }
            )
            zero += actual
            total += mod.weight.numel()
        np.savez_compressed(directory / (str(i) + ".npz"), **packed)
        x = forward_block(layer, x, kw)
        if (i + 1) % 4 == 0:
            status(
                "pruning",
                ratio=ratio,
                layer=i + 1,
                total_layers=28,
                seconds=time.time() - t0,
            )
    params = sum(p.numel() for p in m.parameters())
    rec = {
        "requested_target_sparsity": ratio,
        "actual_target_sparsity": zero / total,
        "target_weight_count": total,
        "target_zero_count": zero,
        "unique_parameter_count_unchanged": params,
        "target_zeros_over_all_parameters": zero / params,
        "retained_weights_exactly_unchanged": True,
        "layers": log,
        "seconds": time.time() - t0,
    }
    dump(record, rec)
    return rec


@torch.inference_mode()
def group_inputs(m, data):
    """Collect the starting activations for each layer group."""
    x, kw = initial(m, data["repair"])
    starts = {}
    for i, layer in enumerate(m.model.layers):
        if i % len(GROUPS[0]) == 0:
            starts[i] = x.cpu()
        x = forward_block(layer, x, kw)
    return starts, kw


@torch.inference_mode()
def calibrate_group(m, targets, starts, kw, group, method, tag):
    """Fit successive repairs within one group using Dense targets."""
    path = OUT / "repairs" / (tag + "_" + method + "_g" + str(group + 1) + ".pt")
    if path.exists():
        return torch.load(path, weights_only=True)
    if method == "random_mean":
        ref = torch.load(
            OUT / "repairs" / (tag + "_mean_g" + str(group + 1) + ".pt"),
            weights_only=True,
        )
        params = {}
        for i, (a, b) in ref.items():
            g = torch.Generator().manual_seed(SEED + 1000 + int(i))
            v = torch.randn(b.shape, generator=g)
            v = v / v.norm() * b.norm()
            params[i] = (torch.ones_like(a), v)
        torch.save(params, path)
        return params
    x = starts[GROUPS[group][0]].cuda()
    params = {}
    stats = []
    for i in GROUPS[group]:
        x = forward_block(m.model.layers[i], x, kw)
        a, b, s = fit(x[:, POS.to(x.device)].cpu(), targets[i], method)
        params[i] = (a, b)
        stats.append({"layer": i + 1, **s})
        x = apply_affine(x, a, b)
    torch.save(params, path)
    dump(path.with_suffix(".json"), stats)
    return params


@torch.inference_mode()
def mmlu(m, samples, choice_ids, pad):
    """Score the four answer tokens and collect question-level states."""
    n = len(samples)
    H = np.empty((n, 28, 3072), dtype=np.float32)
    records = []
    for start in range(0, n, BATCH):
        rr = samples[start : start + BATCH]
        lengths = [len(r["input_ids"]) for r in rr]
        width = max(lengths)
        ids = torch.full((len(rr), width), pad, device="cuda", dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, r in enumerate(rr):
            ids[j, : lengths[j]] = torch.tensor(r["input_ids"], device="cuda")
            mask[j, : lengths[j]] = 1
        idx = torch.tensor(lengths, device="cuda") - 1
        ar = torch.arange(len(rr), device="cuda")
        hooks = []
        for i, layer in enumerate(m.model.layers):

            def capture(mod, ins, out, i=i):
                """Save the requested activation for later comparison."""
                H[start : start + len(rr), i] = out[0][ar, idx].float().cpu().numpy()

            hooks.append(layer.register_forward_hook(capture))
        out = m.model(ids, attention_mask=mask, use_cache=False).last_hidden_state
        logits = m.lm_head(out[ar, idx]).float()
        lp = logits.log_softmax(-1)
        scores = logits[:, choice_ids]
        pred = scores.argmax(-1)
        for j, r in enumerate(rr):
            gold = r["answer"]
            records.append(
                {
                    "id": r["id"],
                    "subject": r["subject"],
                    "gold": gold,
                    "pred": int(pred[j]),
                    "correct": int(pred[j] == gold),
                    "answer_nll": float(-lp[j, choice_ids[gold]]),
                    "choice_nll": float(-scores[j].log_softmax(-1)[gold]),
                    "choice_logits": scores[j].cpu().tolist(),
                    "prompt_tokens": lengths[j],
                }
            )
        for h in hooks:
            h.remove()
    assert np.isfinite(H).all()
    return records, H


@torch.inference_mode()
def ppl_eval(m, blocks):
    """Accumulate next-token losses on disjoint WikiText blocks."""
    records = []
    for start in range(0, len(blocks), BATCH):
        rr = blocks[start : start + BATCH]
        if len({len(r["input_ids"]) for r in rr}) > 1:
            records.extend(ppl_eval(m, rr[:-1]))
            records.extend(ppl_eval(m, rr[-1:]))
            continue
        ids = torch.tensor([r["input_ids"] for r in rr], device="cuda")
        h = m.model(ids, use_cache=False).last_hidden_state
        loss = torch.zeros(len(rr), device="cuda")
        for pos in range(0, ids.shape[1] - 1, 64):
            end = min(pos + 64, ids.shape[1] - 1)
            logits = m.lm_head(h[:, pos:end]).float()
            ce = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                ids[:, pos + 1 : end + 1].reshape(-1),
                reduction="none",
            ).reshape(len(rr), -1)
            loss += ce.sum(1)
        for j, r in enumerate(rr):
            records.append(
                {
                    "start": r["start"],
                    "tokens": len(r["input_ids"]) - 1,
                    "nll_sum": float(loss[j]),
                }
            )
    return records


@torch.inference_mode()
def bandwidth(H):
    """Estimate kernel widths from validation activations."""
    result = []
    for i in range(28):
        x = torch.from_numpy(H[:, i]).cuda()
        dd = torch.cdist(x, x).square()
        result.append(
            float(
                dd[
                    torch.triu(torch.ones_like(dd, dtype=torch.bool), diagonal=1)
                ].median()
            )
        )
    return result


@torch.inference_mode()
def shift_metrics(H, T, bands, records, dense_records):
    """Compare paired representations and answer changes across layers."""
    metrics = []
    group_error = np.zeros((len(H), 4), dtype=np.float64)
    for i in range(28):
        x = torch.from_numpy(H[:, i]).cuda()
        y = torch.from_numpy(T[:, i]).cuda()
        n = len(x)
        xnorm = x.square().sum(1)
        ynorm = y.square().sum(1)
        xx = (xnorm[:, None] + xnorm[None, :] - 2 * x @ x.T).clamp_min(0)
        yy = (ynorm[:, None] + ynorm[None, :] - 2 * y @ y.T).clamp_min(0)
        xy = (xnorm[:, None] + ynorm[None, :] - 2 * x @ y.T).clamp_min(0)
        kxx = torch.exp(-xx / (2 * bands[i]))
        kyy = torch.exp(-yy / (2 * bands[i]))
        kxy = torch.exp(-xy / (2 * bands[i]))
        mmd = float(kxx.mean() + kyy.mean() - 2 * kxy.mean())
        u = float(
            (
                (kxx.sum() - kxx.diag().sum())
                + (kyy.sum() - kyy.diag().sum())
                - 2 * (kxy.sum() - kxy.diag().sum())
            )
            / (n * (n - 1))
        )
        xc = x - x.mean(0)
        yc = y - y.mean(0)
        gx = xc @ xc.T
        gy = yc @ yc.T
        cka = float(
            (gx * gy).sum()
            / (gx.square().sum() * gy.square().sum()).clamp_min(1e-20).sqrt()
        )
        dif = (x - y).square().sum(1)
        denom = ynorm.sum().clamp_min(1e-12)
        mu = (x.mean(0) - y.mean(0)).square().sum() * n / denom
        vx = xc.square().mean(0)
        vy = yc.square().mean(0)
        cov = (xc * yc).mean(0)
        scale = (vx.sqrt() - vy.sqrt()).square().sum() * n / denom
        decorrelation = 2 * ((vx * vy).sqrt() - cov).sum() * n / denom
        item = {
            "layer": i + 1,
            "mmd2_v": mmd,
            "mmd2_paired_u": u,
            "linear_cka": cka,
            "normalized_mse": float(dif.sum() / denom),
            "mean_component": float(mu),
            "scale_component": float(scale),
            "decorrelation_component": float(decorrelation),
        }
        assert abs(item["normalized_mse"] - float(mu + scale + decorrelation)) < 1e-4
        metrics.append(item)
        group_error[:, i // 7] += (dif / ynorm.clamp_min(1e-12)).cpu().numpy() / 7
    for j, r in enumerate(records):
        r["nmse_by_group"] = group_error[j].tolist()
        r["delta_answer_nll_vs_dense"] = (
            r["answer_nll"] - dense_records[j]["answer_nll"]
        )
    return metrics


def summary(records):
    """Aggregate multiple-choice accuracy and confidence."""
    subjects = sorted({r["subject"] for r in records})
    per = {
        s: float(np.mean([r["correct"] for r in records if r["subject"] == s]))
        for s in subjects
    }
    return {
        "n": len(records),
        "accuracy": float(np.mean([r["correct"] for r in records])),
        "macro_accuracy": float(np.mean(list(per.values()))),
        "answer_nll": float(np.mean([r["answer_nll"] for r in records])),
        "choice_nll": float(np.mean([r["choice_nll"] for r in records])),
        "per_subject": per,
    }


@torch.inference_mode()
def model_checks(m, data):
    """Validate the model layout and the evaluation path."""
    seqs = data["repair"][:2]
    ids = torch.tensor(seqs, device="cuda")
    ref = m.model(ids, use_cache=False).last_hidden_state
    x, kw = initial(m, seqs)
    for layer in m.model.layers:
        x = forward_block(layer, x, kw)
    result = m.model.norm(x)
    err = float((result.float() - ref.float()).abs().max())
    assert torch.allclose(result.float(), ref.float(), rtol=0.03, atol=0.03), (
        err,
        "layerwise mismatch",
    )
    handles = install(m, {i: (torch.ones(3072), torch.zeros(3072)) for i in range(28)})
    identity = m.model(ids, use_cache=False).last_hidden_state
    for h in handles:
        h.remove()
    assert torch.equal(ref, identity)
    dump(
        OUT / "model_checks.json",
        {
            "layerwise_max_abs_error": err,
            "identity_hook_bitwise_equal": True,
            "location": "post block, before next norm",
        },
    )


@torch.inference_mode()
def mask_reload_check(m, data, ratio):
    """Verify that saved pruning masks reproduce the same weights."""
    ids = torch.tensor([data["validation"][0]["input_ids"]], device="cuda")
    ref = (
        m.lm_head(m.model(ids, use_cache=False).last_hidden_state[:, -1]).float().cpu()
    )
    other = load()
    prune(other, data, ratio)
    actual = (
        other.lm_head(other.model(ids, use_cache=False).last_hidden_state[:, -1])
        .float()
        .cpu()
    )
    assert torch.equal(actual, ref)
    dump(
        OUT / "masks" / ("wanda_" + str(round(ratio * 100))) / "reload_check.json",
        {
            "logits_bitwise_equal": True,
            "max_abs_error": float((actual - ref).abs().max()),
        },
    )
    del other
    gc.collect()
    torch.cuda.empty_cache()


def evaluate(m, data, name, reference=None, target_layers=None):
    """Evaluate the selected checkpoint and store its predictions and metrics."""
    dst = OUT / "results" / name
    dst.mkdir(exist_ok=True)
    if (dst / "summary.json").exists():
        return read(dst / "summary.json")
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    status("evaluating", configuration=name, part="MMLU validation")
    vr, V = mmlu(m, data["validation"], data["choice_ids"], data["pad_id"])
    status("evaluating", configuration=name, part="MMLU held-out test")
    tr, T = mmlu(m, data["test"], data["choice_ids"], data["pad_id"])
    if reference is None:
        bands = bandwidth(V)
        dump(OUT / "teacher/bandwidths.json", bands)
        np.save(OUT / "teacher/validation_hidden.npy", V)
        np.save(OUT / "teacher/test_hidden.npy", T)
        vm = shift_metrics(V, V, bands, vr, vr)
        tm = shift_metrics(T, T, bands, tr, tr)
    else:
        bands = reference["bands"]
        vm = shift_metrics(V, reference["validation"], bands, vr, reference["vr"])
        tm = shift_metrics(T, reference["test"], bands, tr, reference["tr"])
    if target_layers is not None:
        selection = np.array(target_layers)
        for rr, hh, tt in [
            (vr, V, reference["validation"]),
            (tr, T, reference["test"]),
        ]:
            target = tt[:, selection, :]
            err = ((hh[:, selection, :] - target) ** 2).sum(-1)
            denom = (target**2).sum(-1).clip(1e-12)
            for item, value in zip(rr, (err / denom).mean(1)):
                item["target_nmse"] = float(value)
    dump(dst / "validation_shift.json", vm)
    dump(dst / "test_shift.json", tm)
    dump(dst / "validation_questions.json", vr)
    dump(dst / "test_questions.json", tr)
    del T, V
    gc.collect()
    status("evaluating", configuration=name, part="WikiText-2")
    pr = ppl_eval(m, data["ppl"])
    dump(dst / "ppl_blocks.json", pr)
    tokens = sum(r["tokens"] for r in pr)
    nll = sum(r["nll_sum"] for r in pr) / tokens
    result = {
        "name": name,
        "ppl": math.exp(nll),
        "ppl_nll": nll,
        "ppl_predicted_tokens": tokens,
        "validation": summary(vr),
        "test": summary(tr),
        "shift_test_average": {
            key: float(np.mean([r[key] for r in tm]))
            for key in ["mmd2_v", "normalized_mse", "linear_cka"]
        },
        "seconds": time.time() - t0,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    dump(dst / "summary.json", result)
    print("CONFIG_COMPLETE", json.dumps(result), flush=True)
    return result


def load_reference(source):
    """Load Dense bandwidths, matched states and answer records."""
    return {
        "bands": read(source / "teacher/bandwidths.json"),
        "validation": np.load(source / "teacher/validation_hidden.npy"),
        "test": np.load(source / "teacher/test_hidden.npy"),
        "vr": read(source / "results/dense/validation_questions.json"),
        "tr": read(source / "results/dense/test_questions.json"),
    }


def run_repairs(m, data, ratio, targets, reference):
    """Refit each intervention from its unmodified group input and remove hooks after scoring."""
    starts, kw = group_inputs(m, data)
    tag = f"wanda_{round(100 * ratio)}"
    for method in METHODS:
        for group, layers in enumerate(GROUPS):
            name = f"{tag}_{method}_g{group + 1}"
            if (OUT / "results" / name / "summary.json").exists():
                continue
            status(
                "calibrating_group", configuration=name, layers=[i + 1 for i in layers]
            )
            params = calibrate_group(m, targets, starts, kw, group, method, tag)
            hooks = install(m, params)
            try:
                evaluate(
                    m,
                    data,
                    name,
                    reference,
                    target_layers=layers if len(layers) != 7 else None,
                )
            finally:
                for h in hooks:
                    h.remove()


def main():
    """Evaluate Wanda pruning and seven-layer activation repairs."""
    status("preparing")
    data = prepare()
    unit_checks()
    m = load()
    model_checks(m, data)
    status("teacher_calibration")
    targets = teacher_cache(m, data)
    evaluate(m, data, "dense")
    reference = load_reference(OUT)
    del m
    gc.collect()
    torch.cuda.empty_cache()
    for ratio in [0.1, 0.2]:
        tag = "wanda_" + str(round(ratio * 100))
        m = load()
        status("pruning", ratio=ratio)
        prune(m, data, ratio)
        mask_reload_check(m, data, ratio)
        evaluate(m, data, tag + "_none", reference)
        run_repairs(m, data, ratio, targets, reference)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    status(
        "raw_experiments_complete", completed_configurations=35, total_configurations=35
    )
    (OUT / "RAW_COMPLETE.txt").write_text(datetime.now(timezone.utc).isoformat())


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        status("failed", error=str(e), traceback=traceback.format_exc())
        raise
