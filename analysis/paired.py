"""Paired estimates for the original and cleaned-data protocols."""

import math

import numpy as np

from analysis.results import KINDS, PENALTIES, export, paths

SPECS = [
    ("mmlu", "correct", "mmlu_accuracy", "accuracy"),
    ("wiki", "ppl", "wiki_ppl", "ppl"),
    ("squad", "f1", "squad_token_f1", "token_f1"),
    ("cnn", "rouge1", "cnn_rouge1", "rouge1"),
    ("cnn", "rouge2", "cnn_rouge2", "rouge2"),
    ("cnn", "rougeLsum", "cnn_rougeLsum", "rougeLsum"),
    ("ifeval", "strict_prompt", "ifeval_strict_prompt", "strict_prompt"),
    ("ifeval", "strict_instruction", "ifeval_strict_instruction", "strict_instruction"),
]


def holm(rows, key, source="p_raw"):
    """Adjust p-values in place within a single comparison family."""
    last = 0.0
    for rank, r in enumerate(sorted(rows, key=lambda r: r[source])):
        last = max(last, min(1.0, r[source] * (len(rows) - rank)))
        r[key] = last


def bootstrap(x, den, strata=None, B=20000):
    """Resample matched rows and recompute the weighted means."""
    rng = np.random.default_rng(42)
    out = []
    n = len(x)
    for _ in range(B // 100):
        idx = (
            rng.integers(0, n, (100, n))
            if strata is None
            else np.concatenate(
                [rng.choice(ix, (100, len(ix)), replace=True) for ix in strata], axis=1
            )
        )
        out.append(x[idx].sum(1) / den[idx].sum(1)[:, None])
    return np.vstack(out)


def estimates(records, names, modern):
    """Preserve the original window sampling or use the later block protocol."""
    width = 8 if modern else 1
    for task, key, label, capkey in SPECS:
        ids = sorted(
            records["Dense"][task],
            key=(lambda i: records["Dense"][task][i]["begin"])
            if modern and task == "wiki"
            else None,
        )
        rr = [[records[n][task][i] for i in ids] for n in names]
        strata = None
        if task == "squad":
            groups = sorted({r["group"] for r in rr[0]})
            index = {g: j for j, g in enumerate(groups)}
            x = np.zeros((len(groups), len(names)))
            den = np.zeros(len(groups))
            for j in range(len(ids)):
                i = index[rr[0][j]["group"]]
                den[i] += 1
                for k in range(len(names)):
                    assert rr[k][j]["group"] == rr[0][j]["group"]
                    x[i, k] += rr[k][j]["f1"]
            unit = "SQuAD paragraph clusters; question-weighted ratio"
        elif task == "wiki":
            xx = np.array([[r["nll"] for r in arm] for arm in rr]).T
            dd = np.array([r["tokens"] for r in rr[0]])
            assert all([r["tokens"] for r in arm] == dd.tolist() for arm in rr)
            x = np.array([xx[i : i + width].sum(0) for i in range(0, len(xx), width)])
            den = np.array([dd[i : i + width].sum() for i in range(0, len(dd), width)])
            unit = f"{width}-window blocks, descriptive PPL"
        elif task == "ifeval" and key == "strict_instruction":
            x = np.array([[sum(r[key]) for r in arm] for arm in rr]).T
            den = np.array([len(r[key]) for r in rr[0]])
            assert all([len(r[key]) for r in arm] == den.tolist() for arm in rr)
            unit = "prompt clusters; instruction-weighted ratio"
        else:
            x = np.array([[r[key] for r in arm] for arm in rr], float).T
            den = np.ones(len(ids))
            unit = "paired articles" if task == "cnn" else "paired prompts"
            if modern and task == "mmlu":
                subjects0 = np.array([r["subject"] for r in rr[0]])
                strata = [
                    np.flatnonzero(subjects0 == s) for s in sorted(set(subjects0))
                ]
                unit = "questions stratified within 57 fixed subjects"
        rawpoint = x.sum(0) / den.sum()
        point = np.exp(rawpoint) if task == "wiki" else rawpoint
        boots = bootstrap(x, den, strata)
        boots = np.exp(boots) if task == "wiki" else boots
        rng = np.random.default_rng(68742)
        perms = []
        for start in range(0, 9999, 500):
            signs = (
                2 * rng.integers(0, 2, (min(500, 9999 - start), len(x)), dtype=np.int8)
                - 1
            ).astype(float)
            perms.append(signs @ x)
        perms = np.vstack(perms)
        sums = x.sum(0)

        yield (
            label,
            unit,
            point,
            boots,
            perms,
            sums,
            x,
            task == "mmlu" or key == "strict_prompt",
        )


def families():
    """Specify each contrast family before inspecting any predictions."""
    yield (
        "shift",
        False,
        [
            ("P0", "PKL"),
            ("P0", "PMMD"),
            ("P0", "P0_R0"),
            ("PKL", "PKL_R0"),
            ("PMMD", "PMMD_R0"),
            ("P0_R0", "PKL_R0"),
            ("P0_R0", "PMMD_R0"),
            ("P0_R0", "P0_RKL"),
            ("P0_R0", "P0_RMMD"),
            ("PKL_R0", "PKL_RKL"),
            ("PMMD_R0", "PMMD_RMMD"),
        ],
    )
    yield (
        "fisher",
        False,
        [
            pair
            for f in KINDS
            for k in ("KL", "MMD")
            for pair in zip(paths(k), paths(f))
        ],
    )
    yield (
        "placement",
        True,
        [("P0_RFtask", "P0_RFtask28"), ("P0_RFdeep27", "P0_RFdeep")],
    )
    for stage in ("mixed", "kd"):
        pairs = [
            (
                f"Wiki_R{k}_s42",
                f"Mixed_R{k}_s42" if stage == "mixed" else f"Wiki_R{k}_KD_s42",
            )
            for k in PENALTIES
        ]
        yield stage, True, pairs


def mcnemar(up, down):
    """Return the exact two-sided paired test for discordant binary outcomes."""
    n = up + down
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(up, down) + 1)) / 2**n)


def compare(records):
    """Compute matched score changes, percentile intervals and family-wise p-values."""
    rows = []
    for modern in (False, True):
        specs = [
            (group, pairs)
            for group, mode, pairs in families()
            if mode == modern and all(n in records for pair in pairs for n in pair)
        ]
        if not specs:
            continue
        names = sorted({n for _, pairs in specs for pair in pairs for n in pair})
        for metric, unit, point, boots, perms, sums, x, binary in estimates(
            records, names, modern
        ):
            for family, pairs in specs:
                for pair in pairs:
                    a, b = pair
                    i, j = names.index(a), names.index(b)
                    delta = point[j] - point[i]
                    samples = boots[:, j] - boots[:, i]
                    if binary:
                        up = int(sum(x[:, j] > x[:, i]))
                        down = int(sum(x[:, j] < x[:, i]))
                        p = mcnemar(up, down)
                        method = "exact McNemar"
                    else:
                        p = (
                            1
                            + np.count_nonzero(
                                abs(perms[:, j] - perms[:, i])
                                >= abs(sums[j] - sums[i]) - 1e-10
                            )
                        ) / 10000
                        method = "sign flip"
                    lo, hi = np.quantile(samples, [0.025, 0.975])
                    rows.append(
                        dict(
                            family=family,
                            a=a,
                            b=b,
                            metric=metric,
                            delta=delta,
                            ci95_low=lo,
                            ci95_high=hi,
                            p_raw=p,
                            holm_p=None,
                            method=method,
                            unit=unit,
                        )
                    )
        for group, _ in specs:
            if group != "placement":
                holm([r for r in rows if r["family"] == group], "holm_p")
    export("paired.csv", rows)
