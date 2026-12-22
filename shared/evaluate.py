"""Frozen benchmark protocol with resumable per-example results and layerwise shift."""

import json
import os
import time

import torch
from transformers import AutoTokenizer

from shared.core import (
    LAYERS,
    Capture,
    base,
    ce,
    cleanup,
    hidden,
    kl,
    load,
    mmd,
    model,
    positions,
    save,
    status,
)
from shared.paths import BASE, ROOT, dump, read
from shared.scoring import aggregate, f1


def records(path):
    """Read completed examples and discard only a truncated trailing record."""
    out = []
    if path.exists():
        lines = path.read_text().splitlines()
        for k, s in enumerate(lines):
            try:
                out.append(json.loads(s))
            except json.JSONDecodeError:
                if k != len(lines) - 1:
                    raise
                path.write_text("".join(json.dumps(r) + "\n" for r in out))
    return out


def append(path, rs):
    """Flush a batch of predictions to the resumable JSONL file."""
    with open(path, "a") as f:
        for r in rs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def padded(rows):
    """Left-pad the batch and construct the corresponding attention mask."""
    n = max(len(r["input_ids"]) for r in rows)
    ids = torch.full((len(rows), n), 128001, device="cuda", dtype=torch.long)
    am = torch.zeros_like(ids)
    for j, r in enumerate(rows):
        ids[j, -len(r["input_ids"]) :] = torch.tensor(r["input_ids"], device="cuda")
        am[j, -len(r["input_ids"]) :] = 1
    return ids, am


@torch.inference_mode()
def capabilities(m, data, name):
    """Score all five tasks, skipping previously completed examples."""
    outdir = ROOT / "results" / name
    outdir.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    m.eval()
    summ = {}
    for task in ["mmlu", "wiki", "squad", "cnn", "ifeval"]:
        path = outdir / f"{task}.jsonl"
        rs = records(path)
        seen = {r["id"] for r in rs}
        t = time.time()
        before = len(rs)
        if task == "wiki":
            tokens = data["wiki_test"]
            windows = []
            previous = 0
            for begin in range(0, len(tokens), 512):
                end = min(begin + 2048, len(tokens))
                start = max(1, previous - begin)
                windows.append((begin, end, start))
                previous = end
                if end == len(tokens):
                    break
            for j, (begin, end, start) in enumerate(windows):
                key = f"wiki:{begin}:{end}"
                if key in seen:
                    continue
                loss, n = ce(
                    m, torch.tensor([tokens[begin:end]], device="cuda"), start=start
                )
                r = {
                    "id": key,
                    "nll": float(loss) * n,
                    "tokens": n,
                    "begin": begin,
                    "end": end,
                }
                append(path, [r])
                rs.append(r)
                if j % 10 == 0:
                    status(
                        name + "/wiki",
                        len(rs),
                        len(windows),
                        seconds_per_item=(time.time() - t) / max(1, len(rs) - before),
                    )
            assert sum(r["tokens"] for r in rs) == len(tokens) - 1, (
                "PPL token accounting error"
            )
        else:
            rows = sorted(
                (r for r in data[task] if r["id"] not in seen),
                key=lambda r: (len(r["input_ids"]), r["id"]),
            )
            bs = 8
            offset = 0
            if task == "cnn":
                import nltk
                from rouge_score import rouge_scorer

                scorer = rouge_scorer.RougeScorer(
                    ["rouge1", "rouge2", "rougeLsum"], use_stemmer=True
                )
            if task == "ifeval":
                from instruction_following_eval import evaluation_lib
                from langdetect import DetectorFactory

                DetectorFactory.seed = 0
            while offset < len(rows):
                batch = rows[offset : offset + bs]
                ids, am = padded(batch)
                try:
                    if task == "mmlu":
                        h = hidden(m, ids, am)
                        logits = base(m).lm_head(h[:, -1])
                        pred = logits[:, data["choice_ids"]].argmax(-1).tolist()
                        new = [
                            {
                                "id": r["id"],
                                "subject": r["subject"],
                                "prediction": p,
                                "answer": r["answer"],
                                "correct": int(p == r["answer"]),
                            }
                            for r, p in zip(batch, pred)
                        ]
                    else:
                        limit = {"squad": 64, "cnn": 256, "ifeval": 1024}[task]
                        out = m.generate(
                            input_ids=ids,
                            attention_mask=am,
                            max_new_tokens=limit,
                            do_sample=False,
                            temperature=None,
                            top_p=None,
                            pad_token_id=128001,
                            use_cache=True,
                            num_logits_to_keep=1,
                        )
                        new = []
                        for r, o in zip(batch, out[:, ids.shape[1] :]):
                            pred = tok.decode(o, skip_special_tokens=True)
                            item = {
                                "id": r["id"],
                                "prediction": pred,
                                "generated_tokens": int(
                                    sum(
                                        int(x) not in [128001, 128008, 128009]
                                        for x in o.tolist()
                                    )
                                ),
                            }
                            if task == "squad":
                                item.update(group=r["group"], f1=f1(pred, r["answers"]))
                            elif task == "cnn":
                                scores = scorer.score(
                                    "\n".join(nltk.sent_tokenize(r["reference"])),
                                    "\n".join(nltk.sent_tokenize(pred)),
                                )
                                item.update(
                                    {k: float(v.fmeasure) for k, v in scores.items()}
                                )
                            else:
                                inp = evaluation_lib.InputExample(
                                    **{
                                        k: r[k]
                                        for k in [
                                            "key",
                                            "instruction_id_list",
                                            "prompt",
                                            "kwargs",
                                        ]
                                    }
                                )
                                sc = evaluation_lib.test_instruction_following_strict(
                                    inp, {inp.prompt: pred}
                                )
                                item.update(
                                    strict_prompt=int(sc.follow_all_instructions),
                                    strict_instruction=[
                                        int(v) for v in sc.follow_instruction_list
                                    ],
                                )
                            new.append(item)
                except torch.cuda.OutOfMemoryError:
                    if bs == 1:
                        raise
                    bs = max(1, bs // 2)
                    cleanup()
                    status(
                        name + "/" + task,
                        len(rs),
                        len(data[task]),
                        batch_size_reduced=bs,
                    )
                    continue
                append(path, new)
                rs.extend(new)
                offset += len(batch)
                status(
                    name + "/" + task,
                    len(rs),
                    len(data[task]),
                    seconds_per_item=(time.time() - t) / max(1, len(rs) - before),
                    batch_size=bs,
                )
        summ[task] = aggregate(task, rs)
        dump(outdir / "capabilities.json", summ)
        status(name + "/" + task + "_complete", **summ[task])
    return summ


@torch.inference_mode()
def shift(m, data, name):
    """Measure six representation statistics against Dense at every block."""
    outdir = ROOT / "results" / name
    outdir.mkdir(exist_ok=True)
    target = outdir / "shift.json"
    if target.exists():
        return read(target)
    stats = load(ROOT / "artifacts/stats.pt")
    c = Capture(m, list(range(28)))
    allresult = {}
    for domain, rows in data["shift_inputs"].items():
        f = outdir / f"shift_{domain}.pt"
        if f.exists():
            h = load(f)
        else:
            vals = []
            for j, row in enumerate(rows):
                ids = torch.tensor([row["input_ids"]], device="cuda")
                c.pos = positions(ids.shape[1], 4)
                hidden(m, ids)
                vals.append(c.tensor(list(range(28))).cpu())
                if j % 16 == 0:
                    status(name + "/shift_" + domain, j + 1, 64)
            h = torch.cat(vals).transpose(0, 1).flatten(1, 2).contiguous()
            save(f, h)
        ref = (
            h
            if name == "Dense"
            else load(ROOT / "results/Dense" / f"shift_{domain}.pt")
        )
        rr = []
        for i in range(28):
            x = h[i].float().cuda()
            y = ref[i].float().cuda()
            mu = stats["mean"][i].cuda()
            sd = stats["std"][i].cuda()
            xx = (x - mu) / sd
            yy = (y - mu) / sd
            xc = x - x.mean(0)
            yc = y - y.mean(0)
            kx = xc @ xc.T
            ky = yc @ yc.T
            cka = (kx * ky).sum() / (
                kx.square().sum().sqrt() * ky.square().sum().sqrt()
            ).clamp_min(1e-12)
            rr.append(
                {
                    "layer_1indexed": i + 1,
                    "constrained": i in LAYERS,
                    "mmd2": float(mmd(xx, yy, stats["band"][i].cuda())),
                    "gaussian_kl": float(kl(xx, yy)),
                    "nmse": float(
                        (x - y).square().sum() / y.square().sum().clamp_min(1e-12)
                    ),
                    "linear_cka": float(cka),
                    "mean_shift": float(
                        (x.mean(0) - y.mean(0)).norm()
                        / y.mean(0).norm().clamp_min(1e-6)
                    ),
                    "std_shift": float(
                        (x.std(0, unbiased=False) - y.std(0, unbiased=False)).norm()
                        / y.std(0, unbiased=False).norm().clamp_min(1e-6)
                    ),
                }
            )
        allresult[domain] = rr
    c.close()
    dump(target, allresult)
    return allresult


def evaluate(data, name, mask=None, adapter=None):
    """Evaluate the selected checkpoint and store its predictions and metrics."""
    done = ROOT / "results" / name / "done.json"
    if done.exists():
        return read(done)
    status(name + "/loading")
    t = time.time()
    m = model(mask, adapter)
    if hasattr(m, "merge_and_unload"):
        m = m.merge_and_unload(safe_merge=True)
    cap = capabilities(m, data, name)
    sh = shift(m, data, name)
    result = {
        "name": name,
        "capabilities": cap,
        "shift": sh,
        "seconds_this_invocation": time.time() - t,
    }
    dump(done, result)
    del m
    cleanup()
    status(name + "/complete", seconds=result["seconds_this_invocation"])
    return result
