"""CS687 pilot: paired evaluation and first-order FFN-only LLM-Pruner adapter."""

import argparse
import gc
import hashlib
import json
import os
import re
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from shared.paths import BASE, dump
from shared.paths import P as ROOT
from shared.taylor import (
    SEED,
    count,
    input_tensor,
    load,
    prune_ffn,
    score,
    setup,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


setup()


def rows(name):
    """Read the selected pilot questions from JSONL."""
    return [json.loads(s) for s in (ROOT / "data" / name).read_text().splitlines() if s]


def prepare():
    """Build fixed inputs and record their selection protocol."""
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    choices = {x: tok.encode(x, add_special_tokens=False) for x in "ABCD"}
    assert all(len(v) == 1 for v in choices.values()), choices
    out = {}
    for split in ["test", "validation"]:
        out[split] = []
        for r in rows("mmlu_" + split + ".jsonl"):
            text = (
                "Answer the following multiple-choice question. Respond with only the letter A, B, C, or D.\n\n"
                + r["question"]
                + "\n"
                + "\n".join(k + ". " + v for k, v in zip("ABCD", r["choices"]))
            )
            ids = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                add_generation_prompt=True,
            )
            assert len(ids) < 2048, (r["id"], len(ids))
            out[split].append({**r, "input_ids": ids})
    out["gsm8k"] = []
    for r in rows("gsm8k_test.jsonl"):
        text = (
            r["question"]
            + "\nSolve step by step, then give the final numeric answer after ####."
        )
        ids = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
        )
        out["gsm8k"].append({**r, "input_ids": ids})
    rng = np.random.default_rng(SEED)
    for split, block_count in [("train", 128), ("test", 32)]:
        ids = tok(
            (ROOT / "data" / ("wikitext_" + split + ".txt")).read_text(),
            add_special_tokens=False,
        )["input_ids"]
        starts = rng.choice(
            np.arange(0, len(ids) - 256, 256), size=block_count, replace=False
        )
        out["calibration" if split == "train" else "ppl"] = [
            ids[int(i) : int(i) + 256] for i in starts
        ]
        out[split + "_block_starts"] = starts.tolist()
    out["choice_ids"] = [choices[k][0] for k in "ABCD"]
    dump(ROOT / "data/prepared.json", out)
    dump(
        ROOT / "results/protocol.json",
        {
            "model": "meta-llama/Llama-3.2-3B-Instruct",
            "model_source": "local Llama-3.2-3B-Instruct",
            "official_HF_hash_comparison": "see configs/llama.json",
            "precision": "BF16 inference; FP32 FFN parameters/gradients under BF16 autocast for Taylor scoring",
            "seed": SEED,
            "mmlu": {
                "subjects": 9,
                "per_subject": 50,
                "test_questions": 450,
                "validation_questions": 90,
                "fewshot": 0,
                "template": "official tokenizer chat template; user asks for one letter",
                "likelihood": "argmax of single-token A/B/C/D logits, no choice renormalization for NLL",
                "generation": "greedy, maximum 16 new tokens; strict single A-D letter",
                "subsets": True,
            },
            "gsm8k": {
                "questions": 128,
                "fewshot": 0,
                "max_new_tokens": 256,
                "generation": "greedy, #### last number extractor; missing #### counted incorrect",
                "subsets": True,
            },
            "calibration": "WikiText-2-raw train, 128 disjoint nonoverlapping 256-token blocks",
            "ppl": "WikiText-2-raw test, 32 disjoint nonoverlapping 256-token blocks; subset PPL",
            "pruning": {
                "method": "LLM-Pruner TaylorImportance param_first, group_reduction=sum",
                "target": "all 28 FFNs, gate/up rows coupled to down columns; no attention/residual/layer pruning",
                "ratios": [0.1, 0.2],
                "selection": "layer-wise equal ratio, stable smallest score; 10/20 independently from dense",
            },
            "data_sha256": hashlib.sha256(
                (ROOT / "data/prepared.json").read_bytes()
            ).hexdigest(),
        },
    )
    print("PREPARED", flush=True)


def evaluate(tag, path):
    """Evaluate the selected checkpoint and store its predictions and metrics."""
    dst = ROOT / "results" / tag
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "summary.json").exists():
        print("SKIP_COMPLETE", tag, flush=True)
        return
    data = json.loads((ROOT / "data/prepared.json").read_text())
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    m = load(path)
    assert len(m.model.layers) == 28 and m.config.hidden_size == 3072
    for p in m.parameters():
        p.requires_grad_(False)
    npar = count(m)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    result = []
    latency = []
    eos = m.generation_config.eos_token_id
    if not isinstance(eos, list):
        eos = [eos]
    pad = tok.eos_token_id
    for split in ["validation", "test"]:
        samples = data[split]
        H = np.empty((len(samples), 28, 3072), np.float32)
        lp = np.lib.format.open_memmap(
            dst / (split + "_logp.npy"),
            mode="w+",
            dtype="float32",
            shape=(len(samples), m.config.vocab_size),
        )
        channel = np.zeros((28, 3072), np.float64)
        token_count = 0
        for i, r in enumerate(samples):
            ids = input_tensor(r["input_ids"])
            handles = []
            capture = {}

            def hook(k):
                """Build a hook for one decoder block."""

                def f(module, ins, outs):
                    """Record the final prompt state and the absolute channel activity."""
                    x = outs[0].detach().float()
                    capture[k] = x[0, -1].cpu().numpy()
                    channel[k] += x[0].abs().sum(0).cpu().numpy()

                return f

            for k, l in enumerate(m.model.layers):
                handles.append(l.register_forward_hook(hook(k)))
            with torch.inference_mode():
                torch.cuda.synchronize()
                start = time.perf_counter()
                out = m.model(ids, use_cache=False).last_hidden_state
                logits = m.lm_head(out[:, -1]).float()[0]
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                logp = logits.log_softmax(-1)
                lp[i] = logp.cpu().numpy()
            for h in handles:
                h.remove()
            H[i] = np.stack([capture[k] for k in range(28)])
            token_count += ids.shape[1]
            if split == "test":
                pred = int(logits[data["choice_ids"]].argmax())
                gold = int(r["answer"])
                with torch.inference_mode():
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    gen = m.generate(
                        ids,
                        attention_mask=torch.ones_like(ids),
                        do_sample=False,
                        max_new_tokens=16,
                        pad_token_id=pad,
                        eos_token_id=eos,
                        use_cache=True,
                    )
                    torch.cuda.synchronize()
                    gen_s = time.perf_counter() - start
                text = tok.decode(
                    gen[0, ids.shape[1] :], skip_special_tokens=True
                ).strip()
                parsed = "ABCD".index(text) if text in list("ABCD") else None
                result.append(
                    {
                        "id": r["id"],
                        "subject": r["subject"],
                        "domain": r["domain"],
                        "gold": gold,
                        "pred": pred,
                        "correct": int(pred == gold),
                        "generation": text,
                        "generation_pred": parsed,
                        "generation_correct": int(parsed == gold),
                        "format_failure": int(parsed is None),
                        "answer_nll": float(-logp[data["choice_ids"][gold]]),
                        "prompt_tokens": ids.shape[1],
                        "prefill_seconds": elapsed,
                        "generation_seconds": gen_s,
                        "generated_tokens": gen.shape[1] - ids.shape[1],
                    }
                )
                latency.append(elapsed)
            if (i + 1) % 25 == 0:
                print("EVAL", tag, split, i + 1, len(samples), flush=True)
        lp.flush()
        del lp
        np.save(dst / (split + "_hidden.npy"), H)
        np.save(dst / (split + "_channel_abs.npy"), channel / token_count)
        dump(dst / (split + "_ids.json"), [r["id"] for r in samples])
    dump(dst / "mmlu.json", result)
    gsm = []
    for i, r in enumerate(data["gsm8k"]):
        ids = input_tensor(r["input_ids"])
        with torch.inference_mode():
            gen = m.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=256,
                pad_token_id=pad,
                eos_token_id=eos,
                use_cache=True,
            )
        text = tok.decode(gen[0, ids.shape[1] :], skip_special_tokens=True)
        matches = re.findall(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
        target = r["answer"].split("####")[-1].strip().replace(",", "")
        answer = matches[-1].replace(",", "") if matches else None
        try:
            correct = answer is not None and float(answer) == float(target)
        except ValueError:
            correct = False
        gsm.append(
            {
                "id": r["id"],
                "correct": int(correct),
                "answer": answer,
                "gold": target,
                "generation": text,
                "format_failure": int(not matches),
                "generated_tokens": gen.shape[1] - ids.shape[1],
                "truncated": int(
                    gen.shape[1] - ids.shape[1] == 256 and int(gen[0, -1]) not in eos
                ),
            }
        )
        if (i + 1) % 16 == 0:
            print("GSM8K", tag, i + 1, flush=True)
    dump(dst / "gsm8k.json", gsm)
    losses = []
    with torch.inference_mode():
        for seq in data["ppl"]:
            x = input_tensor(seq)
            losses.append(float(m(x, labels=x, use_cache=False).loss))
    summary = {
        "tag": tag,
        "parameters": npar,
        "parameter_bytes": sum(p.numel() * p.element_size() for p in m.parameters()),
        "mmlu_n": len(result),
        "mmlu_accuracy": float(np.mean([r["correct"] for r in result])),
        "mmlu_generation_accuracy": float(
            np.mean([r["generation_correct"] for r in result])
        ),
        "mmlu_format_failure": float(np.mean([r["format_failure"] for r in result])),
        "answer_token_nll": float(np.mean([r["answer_nll"] for r in result])),
        "gsm8k_n": len(gsm),
        "gsm8k_accuracy": float(np.mean([r["correct"] for r in gsm])),
        "gsm8k_truncation": float(np.mean([r["truncated"] for r in gsm])),
        "wikitext_test_subset_ppl": float(np.exp(np.mean(losses))),
        "prefill_median_seconds": float(np.median(latency[5:])),
        "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "total_seconds": time.monotonic() - t0,
        "domains": {},
    }
    for domain in sorted(set(r["domain"] for r in result)):
        rr = [r for r in result if r["domain"] == domain]
        summary["domains"][domain] = {
            k: float(np.mean([r[k] for r in rr]))
            for k in ["correct", "generation_correct", "format_failure", "answer_nll"]
        }
    dense_count = (
        npar
        if tag == "dense"
        else json.loads((ROOT / "results/dense/summary.json").read_text())["parameters"]
    )
    summary["parameters_removed_pct"] = 100 * (1 - npar / dense_count)
    dump(dst / "summary.json", summary)
    print("EVALUATION_COMPLETE", json.dumps(summary), flush=True)
    del m
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "evaluate", "score", "prune"])
    p.add_argument("--tag", default="dense")
    p.add_argument("--ratio", type=float, default=0.2)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare()
    elif a.stage == "score":
        score(ROOT, BASE)
    elif a.stage == "prune":
        prune_ffn(ROOT, BASE, a.ratio, tied=False)
    else:
        evaluate(a.tag, BASE if a.tag == "dense" else ROOT / "models" / a.tag)
