"""Reproducible Qwen2.5-1.5B pruning pilot; base-model, zero-shot evaluation."""

import argparse
import collections
import gc
import hashlib
import json
import math
import platform
import re
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from experiments.qwen.adapter import BASE, ROOT, prune
from shared.paths import dump
from shared.taylor import SEED, count, load, score


def prepare():
    """Build fixed inputs and record their selection protocol."""
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    out = {}
    rng = np.random.default_rng(SEED)
    train = tok(
        (ROOT / "data/wikitext_train.txt").read_text(), add_special_tokens=False
    )["input_ids"]
    starts = rng.choice(np.arange(0, len(train) - 255, 256), 128, replace=False)
    out["calibration"] = [train[int(i) : int(i) + 256] for i in starts]
    out["calibration_starts"] = starts.tolist()
    test = tok((ROOT / "data/wikitext_test.txt").read_text(), add_special_tokens=False)[
        "input_ids"
    ]
    out["ppl"] = [
        test[i : i + 512]
        for i in range(0, len(test), 512)
        if len(test[i : i + 512]) > 1
    ]
    labels = [tok.encode(" " + s, add_special_tokens=False) for s in "ABCD"]
    assert all(len(x) == 1 for x in labels), labels
    out["choice_ids"] = [x[0] for x in labels]
    out["mmlu"] = []
    out["gsm8k"] = []
    for line in (ROOT / "data/mmlu_test.jsonl").read_text().splitlines():
        r = json.loads(line)
        text = (
            "The following are multiple choice questions (with answers) about "
            + r["subject"].replace("_", " ")
            + ".\n\n"
            + r["question"]
            + "\n"
            + "\n".join(k + ". " + v for k, v in zip("ABCD", r["choices"]))
            + "\nAnswer:"
        )
        out["mmlu"].append(
            {**r, "input_ids": tok.encode(text, add_special_tokens=False)}
        )
    for line in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines():
        r = json.loads(line)
        text = (
            "Question: "
            + r["question"]
            + "\nSolve step by step, then give the final numeric answer after ####.\nAnswer:"
        )
        out["gsm8k"].append(
            {**r, "input_ids": tok.encode(text, add_special_tokens=False)}
        )
    dump(ROOT / "data/prepared.json", out)
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT / "data").iterdir()
        if p.is_file()
    }
    protocol = {
        "model": "Qwen/Qwen2.5-1.5B",
        "variant": "base, not Instruct",
        "seed": SEED,
        "calibration": {
            "source": "WikiText-2-raw train",
            "blocks": 128,
            "tokens_per_block": 256,
            "nonoverlapping": True,
            "starts": starts.tolist(),
        },
        "pruning": {
            "implementation": "official LLM-Pruner DependencyGraph, TaylorImportance(param_first, group_reduction=sum, normalizer=None)",
            "score": "sum(abs(weight * mean calibration gradient)) over coupled gate/up rows and down columns",
            "target": "all 28 FFN intermediate widths; no attention/residual/layer pruning",
            "ratios": [0.1, 0.2],
            "independent_from_dense": True,
            "recovery": "none; no LoRA or other post-training",
        },
        "precision": "BF16 inference; FP32 FFN weights/gradients with BF16 autocast during scoring",
        "attention_backend": "sdpa",
        "mmlu": {
            "questions": len(out["mmlu"]),
            "subjects": dict(collections.Counter(r["subject"] for r in out["mmlu"])),
            "fewshot": 0,
            "prompt": "plain base-model question with choices and Answer:",
            "scoring": "argmax of one-token space-prefixed A/B/C/D continuations",
            "subset": True,
        },
        "gsm8k": {
            "questions": len(out["gsm8k"]),
            "fewshot": 0,
            "batch_size": 8,
            "generation": "greedy, max_new_tokens=256",
            "parser": "last #### numeric answer; missing marker incorrect",
            "subset": True,
        },
        "ppl": {
            "dataset": "full cached WikiText-2-raw test text",
            "context": 512,
            "nonoverlapping": True,
            "blocks": len(out["ppl"]),
            "predicted_tokens": sum(len(x) - 1 for x in out["ppl"]),
            "first_token_each_block": "excluded",
            "tail": "included if length >= 2",
        },
        "benchmark": {
            "batch": 1,
            "prompt_tokens": 128,
            "new_tokens": 64,
            "warmup": 2,
            "repeats": 5,
            "synchronize_cuda": True,
            "shared_server": True,
        },
        "data_sha256": hashes,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "llm_pruner_commit": (ROOT.parent / "results/llm_pruner_commit.txt")
        .read_text()
        .strip(),
        "model_source": str(BASE),
    }
    dump(ROOT / "results/protocol.json", protocol)
    print("PREPARED", len(out["mmlu"]), len(out["gsm8k"]), len(out["ppl"]), flush=True)


def evaluate(tag):
    """Evaluate the selected checkpoint and store its predictions and metrics."""
    dst = ROOT / "results" / tag
    dst.mkdir(exist_ok=True)
    if (dst / "summary.json").exists():
        print("SKIP_COMPLETE", tag, flush=True)
        return
    data = json.loads((ROOT / "data/prepared.json").read_text())
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    tok.padding_side = "left"
    tok.pad_token = tok.eos_token
    m = load(BASE if tag == "dense" else ROOT / "models" / tag)
    for p in m.parameters():
        p.requires_grad_(False)
    assert m.config.hidden_size == 1536 and len(m.model.layers) == 28
    assert m.model.embed_tokens.weight.data_ptr() == m.lm_head.weight.data_ptr()
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    mmlu = []
    gsm = []
    losses = []
    token_count = 0
    with torch.inference_mode():
        for start in range(0, len(data["mmlu"]), 16):
            rr = data["mmlu"][start : start + 16]
            batch = tok.pad(
                {"input_ids": [r["input_ids"] for r in rr]}, return_tensors="pt"
            ).to("cuda")
            positions = batch.attention_mask.cumsum(-1) - 1
            positions.masked_fill_(batch.attention_mask == 0, 0)
            hidden = m.model(
                **batch, position_ids=positions, use_cache=False
            ).last_hidden_state[:, -1]
            logits = m.lm_head(hidden).float()
            selected = logits[:, data["choice_ids"]]
            pred = selected.argmax(-1)
            logp = logits.log_softmax(-1)
            for i, r in enumerate(rr):
                gold = int(r["answer"])
                mmlu.append(
                    {
                        "id": r["id"],
                        "subject": r["subject"],
                        "gold": gold,
                        "pred": int(pred[i]),
                        "correct": int(int(pred[i]) == gold),
                        "answer_nll": float(-logp[i, data["choice_ids"][gold]]),
                        "candidate_logits": selected[i].cpu().tolist(),
                    }
                )
        dump(dst / "mmlu.json", mmlu)
        print("MMLU", tag, float(np.mean([r["correct"] for r in mmlu])), flush=True)
        eos = m.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        for start in range(0, len(data["gsm8k"]), 8):
            rr = data["gsm8k"][start : start + 8]
            batch = tok.pad(
                {"input_ids": [r["input_ids"] for r in rr]}, return_tensors="pt"
            ).to("cuda")
            gen = m.generate(
                **batch,
                do_sample=False,
                max_new_tokens=256,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
            for i, r in enumerate(rr):
                ids = gen[i, batch.input_ids.shape[1] :].tolist()
                ended = next((j for j, t in enumerate(ids) if t in eos_ids), len(ids))
                text = tok.decode(ids[:ended], skip_special_tokens=True)
                matches = re.findall(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
                answer = matches[-1].replace(",", "") if matches else None
                gold = r["answer"].split("####")[-1].strip().replace(",", "")
                try:
                    correct = answer is not None and float(answer) == float(gold)
                except ValueError:
                    correct = False
                gsm.append(
                    {
                        "id": r["id"],
                        "gold": gold,
                        "answer": answer,
                        "correct": int(correct),
                        "format_failure": int(answer is None),
                        "truncated": int(ended == 256),
                        "generated_tokens": min(ended + 1, len(ids)),
                        "generation": text,
                    }
                )
            print("GSM8K", tag, min(start + 8, len(data["gsm8k"])), flush=True)
        dump(dst / "gsm8k.json", gsm)
        for i, seq in enumerate(data["ppl"]):
            x = torch.tensor([seq], device="cuda")
            n = len(seq) - 1
            loss = float(m(x, labels=x, use_cache=False).loss)
            assert math.isfinite(loss)
            losses.append({"block": i, "nll": loss, "predicted_tokens": n})
            token_count += n
            if (i + 1) % 100 == 0:
                print("PPL", tag, i + 1, len(data["ppl"]), flush=True)
        dump(dst / "ppl_blocks.json", losses)
        peak = torch.cuda.max_memory_allocated() / 2**30
        prompt = torch.tensor([data["ppl"][0][:128]], device="cuda")
        mask = torch.ones_like(prompt)
        times = []
        for i in range(7):
            torch.cuda.synchronize()
            start = time.perf_counter()
            gen = m.generate(
                prompt,
                attention_mask=mask,
                do_sample=False,
                min_new_tokens=64,
                max_new_tokens=64,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
            torch.cuda.synchronize()
            dt = time.perf_counter() - start
            assert gen.shape[1] - prompt.shape[1] == 64
            if i >= 2:
                times.append(dt)
    mean = lambda rows, k: float(np.mean([r[k] for r in rows]))
    summary = {
        "tag": tag,
        "parameters": count(m),
        "parameter_bytes": sum(p.numel() * p.element_size() for p in m.parameters()),
        "mmlu_n": len(mmlu),
        "mmlu_accuracy": mean(mmlu, "correct"),
        "mmlu_answer_nll": mean(mmlu, "answer_nll"),
        "gsm8k_n": len(gsm),
        "gsm8k_accuracy": mean(gsm, "correct"),
        "gsm8k_format_failure": mean(gsm, "format_failure"),
        "gsm8k_truncation": mean(gsm, "truncated"),
        "wikitext_ppl": math.exp(
            sum(r["nll"] * r["predicted_tokens"] for r in losses) / token_count
        ),
        "ppl_predicted_tokens": token_count,
        "peak_eval_allocated_GiB": peak,
        "fixed_128_prompt_64_generation_seconds": times,
        "fixed_generation_median_seconds": float(np.median(times)),
        "fixed_generation_tokens_per_second": 64 / float(np.median(times)),
        "evaluation_seconds": time.monotonic() - t0,
    }
    dump(dst / "summary.json", summary)
    print("EVALUATION_COMPLETE", json.dumps(summary), flush=True)
    del m
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "score", "prune", "evaluate"])
    p.add_argument("--ratio", type=float, default=0.1)
    p.add_argument("--tag", default="dense")
    a = p.parse_args()
    if a.stage == "prepare":
        prepare()
    elif a.stage == "evaluate":
        evaluate(a.tag)
    elif a.stage == "prune":
        prune(a.ratio)
    else:
        started = time.monotonic()
        score(ROOT, BASE)
        if not (ROOT / "results/scoring_runtime.json").exists():
            dump(
                ROOT / "results/scoring_runtime.json",
                {"seconds": time.monotonic() - started},
            )
