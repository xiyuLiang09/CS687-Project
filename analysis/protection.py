"""Matched accuracy and perplexity checks for the two layer-protection experiments."""

import math
from statistics import fmean

import numpy as np

from analysis.paired import holm, mcnemar
from analysis.results import export
from shared.paths import P, read


def paired_interval(rows, base, seed=687, repetitions=2000):
    """Bootstrap paired questions within each subject for the protection experiments."""
    assert [r["id"] for r in rows] == [r["id"] for r in base]
    differences = np.array(
        [
            [r["correct"] - b["correct"], r["answer_nll"] - b["answer_nll"]]
            for r, b in zip(rows, base)
        ],
        dtype=float,
    )
    subjects = sorted({r["subject"] for r in rows})
    groups = [
        np.array([i for i, r in enumerate(rows) if r["subject"] == s]) for s in subjects
    ]
    rng = np.random.default_rng(seed)
    boot = np.zeros((repetitions, 2))
    for indices in groups:
        draws = rng.choice(indices, (repetitions, len(indices)), replace=True)
        boot += differences[draws].sum(1) / len(rows)
    low, high = np.quantile(boot, [0.025, 0.975], axis=0)
    gained = sum(r["correct"] and not b["correct"] for r, b in zip(rows, base))
    lost = sum(b["correct"] and not r["correct"] for r, b in zip(rows, base))
    p = mcnemar(gained, lost)
    return {
        "accuracy_delta_pp": float(differences[:, 0].mean() * 100),
        "accuracy_ci95_pp": [float(low[0] * 100), float(high[0] * 100)],
        "answer_nll_delta": float(differences[:, 1].mean()),
        "answer_nll_ci95": [float(low[1]), float(high[1])],
        "wrong_to_right": int(gained),
        "right_to_wrong": int(lost),
        "mcnemar_exact_p": float(p),
    }


def ppl_interval(rows, base, repetitions=2000, block_length=8):
    """Exploratory circular moving-block bootstrap; preserve nearby block dependence."""
    assert [(r["start"], r["tokens"]) for r in rows] == [
        (r["start"], r["tokens"]) for r in base
    ]
    rng = np.random.default_rng(687)
    n = len(rows)
    starts = rng.integers(0, n, size=(repetitions, int(np.ceil(n / block_length))))
    idx = ((starts[:, :, None] + np.arange(block_length)) % n).reshape(repetitions, -1)[
        :, :n
    ]
    counts = np.array([r["tokens"] for r in rows])
    a = np.array([r["nll_sum"] for r in rows])
    b = np.array([r["nll_sum"] for r in base])
    aa = a[idx].sum(1) / counts[idx].sum(1)
    bb = b[idx].sum(1) / counts[idx].sum(1)
    return {
        "ppl_delta_ci95_exploratory": np.quantile(
            np.exp(aa) - np.exp(bb), [0.025, 0.975]
        ).tolist(),
        "ppl_nll_delta_ci95_exploratory": np.quantile(aa - bb, [0.025, 0.975]).tolist(),
        "ppl_bootstrap_block_length": block_length,
    }


def main():
    """Verify both budgets independently and compare the three protected conditions."""
    metrics = []
    pairs = []
    shift = []
    for stage in ("protect_wanda", "protect_structured"):
        folder = P / stage / "results"
        questions, blocks, results = {}, {}, {}
        for name in ("dense", "A", "B", "C"):
            root = folder / name
            rows = questions[name] = read(root / "test_questions.json")
            data = blocks[name] = read(root / "ppl_blocks.json")
            saved = results[name] = read(root / "summary.json")
            assert len(rows) == len({r["id"] for r in rows}) == 1446
            assert len(data) == 565 and sum(r["tokens"] for r in data) == 288371
            acc = fmean(r["correct"] for r in rows)
            ppl = math.exp(sum(r["nll_sum"] for r in data) / 288371)
            assert (
                abs(acc - saved["test"]["accuracy"]) < 1e-12
                and abs(ppl - saved["ppl"]) < 1e-10
            )
            metrics.append(
                dict(
                    stage=stage,
                    condition=name,
                    accuracy_pct=100 * acc,
                    wiki_ppl=ppl,
                    nll=saved["test"]["answer_nll"],
                )
            )
            for split in ("test", "validation", "wiki_test"):
                layers = read(root / (split + "_shift.json"))
                assert [r["layer"] for r in layers] == list(range(1, 29))
                shift.extend(
                    dict(stage=stage, condition=name, split=split, **r) for r in layers
                )
        family = []
        for name, base in [
            ("B", "A"),
            ("C", "A"),
            ("B", "C"),
            ("A", "dense"),
            ("B", "dense"),
            ("C", "dense"),
        ]:
            family.append(
                dict(
                    stage=stage,
                    condition=name,
                    reference=base,
                    **paired_interval(questions[name], questions[base]),
                    **ppl_interval(blocks[name], blocks[base]),
                    ppl_delta=results[name]["ppl"] - results[base]["ppl"],
                    ppl_nll_delta=results[name]["ppl_nll"] - results[base]["ppl_nll"],
                )
            )
        for group in [family[:3], family[3:]]:
            holm(group, "mcnemar_holm_p", "mcnemar_exact_p")
        pairs.extend(family)
    export("protection.csv", metrics)
    export("protection_pairs.csv", pairs)
    export("protection_layers.csv", shift)


if __name__ == "__main__":
    main()
