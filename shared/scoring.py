"""Benchmark aggregation independent of model inference."""

import collections
import math
import re
import string

import numpy as np

SEED = 42


def normalize(s):
    """Lowercase answers and strip English articles and punctuation."""
    return " ".join(
        re.sub(
            r"\b(a|an|the)\b",
            " ",
            "".join(c for c in s.lower() if c not in string.punctuation),
        ).split()
    )


def f1(pred, answers):
    """Take the best token F1 over the accepted answers."""

    def one(a):
        """Compare the prediction with one reference as multisets of words."""
        p = normalize(pred).split()
        a = normalize(a).split()
        n = sum((collections.Counter(p) & collections.Counter(a)).values())
        if not p or not a:
            return float(p == a)
        return 2 * n / (len(p) + len(a))

    return max(one(a) for a in answers)


def ci(values):
    """Estimate a percentile interval for unpaired summary accuracy."""
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(SEED)
    bs = np.array([rng.choice(a, len(a), replace=True).mean() for _ in range(1000)])
    return [float(x) for x in np.quantile(bs, [0.025, 0.975])]


def aggregate(task, rs):
    """Combine benchmark rows with the task's original denominator."""
    if task == "wiki":
        loss = sum(r["nll"] for r in rs) / sum(r["tokens"] for r in rs)
        return {
            "ppl": math.exp(loss),
            "nll": loss,
            "tokens": sum(r["tokens"] for r in rs),
            "windows": len(rs),
        }
    if task == "mmlu":
        return {
            "accuracy": float(np.mean([r["correct"] for r in rs])),
            "n": len(rs),
            "ci95": ci([r["correct"] for r in rs]),
        }
    if task == "squad":
        return {"token_f1": float(np.mean([r["f1"] for r in rs])), "n": len(rs)}
    if task == "cnn":
        return {
            **{
                k: float(np.mean([r[k] for r in rs]))
                for k in ["rouge1", "rouge2", "rougeLsum"]
            },
            "n": len(rs),
        }
    return {
        "strict_prompt": float(np.mean([r["strict_prompt"] for r in rs])),
        "strict_instruction": sum(sum(r["strict_instruction"]) for r in rs)
        / sum(len(r["strict_instruction"]) for r in rs),
        "n": len(rs),
        "instruction_count": sum(len(r["strict_instruction"]) for r in rs),
    }
