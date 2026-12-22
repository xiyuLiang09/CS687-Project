"""Rebuild the Llama results from per-example predictions and layer measurements."""

import argparse
import csv
import json
import math
from collections import Counter

from shared.paths import REPO, P
from shared.scoring import aggregate

COUNTS = {"mmlu": 1140, "wiki": 562, "squad": 300, "cnn": 150, "ifeval": 200}
METRICS = {
    "mmlu": ["accuracy"],
    "wiki": ["ppl"],
    "squad": ["token_f1"],
    "cnn": ["rouge1", "rouge2", "rougeLsum"],
    "ifeval": ["strict_prompt", "strict_instruction"],
}
SHIFT = ("mmd2", "gaussian_kl", "nmse", "linear_cka", "mean_shift", "std_shift")
KINDS = ("Ftask", "Flm", "Fshallow", "Fdeep")
PENALTIES = ("0", "KL", "MMD", "Flm")


def paths(kind):
    """List the pruning, ordinary recovery, recovery-only and joint constraints."""
    return ["P" + kind, "P" + kind + "_R0", "P0_R" + kind, "P" + kind + "_R" + kind]


def groups():
    """Read the original arm names once, excluding inherited controls."""
    yield (
        "shift",
        [
            "Dense",
            "P0",
            "PKL",
            "PMMD",
            "P0_R0",
            "PKL_R0",
            "PMMD_R0",
            "P0_RKL",
            "P0_RMMD",
            "PKL_RKL",
            "PMMD_RMMD",
        ],
    )
    yield "fisher", [n for k in KINDS for n in paths(k)]
    yield (
        "layers",
        [
            "P0_R" + k
            for k in json.loads((REPO / "configs/layers.json").read_text())["layers"]
        ],
    )
    for name in ("mixed", "kd"):
        yield (
            name,
            json.loads((REPO / "configs" / (name + ".json")).read_text())["groups"],
        )


def export(name, rows):
    """Write a table only after all of its rows have been checked."""
    folder = P / "analysis"
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_group(folder, baseline):
    """Check matched examples and recompute all eight scores from saved rows."""
    saved = json.loads((folder / "capabilities.json").read_text())
    scores = {}
    records = {}
    for task, count in COUNTS.items():
        rows = [
            json.loads(line)
            for line in (folder / f"{task}.jsonl").read_text().splitlines()
        ]
        indexed = {r["id"]: r for r in rows}
        assert len(indexed) == len(rows) == count, (folder, task)
        if baseline:
            assert indexed.keys() == baseline[task].keys(), (folder, task)
        if task == "mmlu":
            subjects = Counter(r["subject"] for r in rows)
            assert len(subjects) == 57 and set(subjects.values()) == {20}
            for r in rows:
                assert (r["prediction"] == r["answer"]) == r["correct"]
                if baseline:
                    assert baseline[task][r["id"]]["answer"] == r["answer"]
        if task == "wiki":
            assert sum(r["tokens"] for r in rows) == 288935
        if task == "ifeval":
            assert sum(len(r["strict_instruction"]) for r in rows) == 317
        result = aggregate(task, rows)
        for key in METRICS[task]:
            v = result[key]
            assert math.isfinite(v) and abs(v - saved[task][key]) < 1e-10, (
                folder,
                task,
                key,
            )
            scores[key] = v
        records[task] = indexed
    shift = json.loads((folder / "shift.json").read_text())
    assert shift.keys() == COUNTS.keys()
    layers = []
    for domain, values in shift.items():
        assert [v["layer_1indexed"] for v in values] == list(range(1, 29))
        for v in values:
            assert all(math.isfinite(v[k]) for k in SHIFT)
            layers.append(
                dict(
                    model=folder.name,
                    domain=domain,
                    layer=v["layer_1indexed"],
                    **{k: v[k] for k in SHIFT},
                )
            )
    return scores, records, layers


def transitions(records):
    """Split MMLU successes by whether Dense and P0 answered correctly."""
    output = []
    for name, tasks in records.items():
        counts = Counter()
        for key, r in tasks["mmlu"].items():
            d = bool(records["Dense"]["mmlu"][key]["correct"])
            p = bool(records["P0"]["mmlu"][key]["correct"])
            counts[d, p, bool(r["correct"])] += 1
        for d in [False, True]:
            for p in [False, True]:
                output.append(
                    dict(
                        model=name,
                        dense_correct=int(d),
                        p0_correct=int(p),
                        correct=counts[d, p, True],
                        incorrect=counts[d, p, False],
                    )
                )
    return output


def main():
    """Verify complete runs and optionally repeat the paired statistical analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--all", action="store_true", help="Require all 43 states.")
    args = parser.parse_args()
    records = {}
    scores = []
    layers = []
    for stage, names in groups():
        root = P / stage / "results"
        if not args.all and stage != "shift" and not (P / stage / "complete").exists():
            continue
        for name in names:
            values, records[name], shift = read_group(root / name, records.get("Dense"))
            scores.append(dict(model=name, **values))
            layers.extend(shift)
        print(stage, len(names), "states checked", flush=True)
    export("scores.csv", scores)
    export("shift.csv", layers)
    export("mmlu.csv", transitions(records))
    if args.all:
        from analysis.tables import summarize

        summarize(scores, layers, records)
    if args.paired:
        from analysis.paired import compare

        compare(records)


if __name__ == "__main__":
    main()
