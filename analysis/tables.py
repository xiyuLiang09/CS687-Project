"""Contrasts and layer summaries for Tables 2, 4, C2, D1-D2 and E1-E3."""

from collections import Counter, defaultdict
from statistics import fmean

from scipy.stats import spearmanr

from analysis.results import COUNTS, KINDS, PENALTIES, SHIFT, export
from shared.paths import P, read

LAYOUTS = ["shallow", "early_middle", "late_middle", "deep", "deep27", "task", "task28"]
SWAPS = [("Spread", "P0_RFtask", "P0_RFtask28"), ("Deep", "P0_RFdeep27", "P0_RFdeep")]


def distances(rows):
    """Average over matched domain-block cells after converting CKA to a distance."""
    return {
        ("cka_gap" if k == "linear_cka" else k): fmean(
            1 - r[k] if k == "linear_cka" else r[k] for r in rows
        )
        for k in SHIFT
    }


def changes(base, new):
    """Express distance changes relative to the indicated reference."""
    return {k + "_pct": 100 * (new[k] / v - 1) for k, v in base.items()}


def contrasts():
    """Pair each treatment with a run using the same pruning checkpoint."""
    for k in ["KL", "MMD", "Flm"] + ["F" + layout for layout in LAYOUTS]:
        yield "recovery", "P0", "P0_R0", "P0_R" + k
    for k in ("KL", "MMD", *KINDS):
        yield "recovery", "P" + k, "P" + k + "_R0", "P" + k + "_R" + k
    for k in PENALTIES:
        yield "mixed", "P0", f"Wiki_R{k}_s42", f"Mixed_R{k}_s42"
        yield "kd", "P0", f"Wiki_R{k}_s42", f"Wiki_R{k}_KD_s42"


def answers(a, b):
    """Compare paired predictions and count changes by the true answer letter."""
    assert a.keys() == b.keys()
    x = Counter(r["prediction"] for r in a.values())
    y = Counter(r["prediction"] for r in b.values())
    rows = [(a[i], b[i]) for i in a]
    result = dict(
        corrected=sum(not r["correct"] and s["correct"] for r, s in rows),
        lost=sum(r["correct"] and not s["correct"] for r, s in rows),
        disagreement_pct=100
        * fmean(r["prediction"] != s["prediction"] for r, s in rows),
        total_variation_pct=50 * sum(abs(x[j] - y[j]) for j in range(4)) / len(rows),
    )
    for j, letter in enumerate("ABCD"):
        result["predicted_" + letter] = y[j] - x[j]
        result["correct_" + letter] = sum(
            int(s["correct"]) - int(r["correct"]) for r, s in rows if r["answer"] == j
        )
    return result


def summarize(scores, layers, records):
    """Rebuild paired performance and shift tables from the full set of states."""
    values = {r["model"]: {k: v for k, v in r.items() if k != "model"} for r in scores}
    cells = defaultdict(list)
    for r in layers:
        cells[r["model"]].append(r)
    avg = {n: distances(rows) for n, rows in cells.items()}
    output = []
    for family, parent, a, b in contrasts():
        base = values[a]
        new = values[b]
        deltas = {k: (new[k] - v) * (1 if k == "ppl" else 100) for k, v in base.items()}
        retained = (
            100
            * (values[parent]["ppl"] - new["ppl"])
            / (values[parent]["ppl"] - base["ppl"])
        )
        output.append(
            dict(
                family=family,
                parent=parent,
                reference=a,
                treatment=b,
                ppl_reduction_retained_pct=retained,
                **deltas,
                **changes(avg[a], avg[b]),
                **answers(records[a]["mmlu"], records[b]["mmlu"]),
            )
        )
    export("contrasts.csv", output)
    layer_tables(cells, values, records)
    validation()


def layer_tables(cells, values, records):
    """Separate pooled measurements from the last prediction token on MMLU."""
    layout_rows = {}
    for name in ["P0_R0"] + ["P0_RF" + k for k in LAYOUTS]:
        audit = read(P / "layers" / "audit" / (name + "_output.json"))
        assert audit["name"] == name and audit["n"] == 64 and audit["temperature"] == 1
        cells_by_domain = {(r["domain"], r["layer"]): r["nmse"] for r in cells[name]}
        domain_means = {
            d: fmean(cells_by_domain[d, i] for i in range(1, 29)) for d in COUNTS
        }
        layout_rows[name] = dict(
            model=name,
            accuracy=values[name]["accuracy"],
            **domain_means,
            mean_nmse=fmean(domain_means.values()),
            mmlu_28=cells_by_domain["mmlu", 28],
            **{
                k: audit[k]
                for k in ("pre_rms_nmse", "post_rms_nmse", "output_kl_dense_to_model")
            },
        )
    export("layouts.csv", list(layout_rows.values()))
    bands = []
    positions = []
    keys = ["mmlu_28", "pre_rms_nmse", "post_rms_nmse", "output_kl_dense_to_model"]
    for layout, a, b in SWAPS:
        for lo, hi in [(1, 27), (28, 28), (1, 28)]:
            ref, new = [
                distances([r for r in cells[n] if lo <= r["layer"] <= hi])
                for n in (a, b)
            ]
            bands.append(dict(layout=layout, start=lo, end=hi, **changes(ref, new)))
        ref, new = [{k: layout_rows[n][k] for k in keys} for n in (a, b)]
        positions.append(
            dict(
                layout=layout,
                **changes(ref, new),
                **answers(records[a]["mmlu"], records[b]["mmlu"]),
            )
        )
    export("blocks.csv", bands)
    export("positions.csv", positions)
    ranks = []
    for k in keys:
        for omitted in [None, *LAYOUTS]:
            rows = [layout_rows["P0_RF" + n] for n in LAYOUTS if n != omitted]
            rho = spearmanr(
                [r[k] for r in rows], [r["accuracy"] for r in rows]
            ).statistic
            ranks.append(dict(metric=k, omitted=omitted, rho=rho))
    export("ranks.csv", ranks)


def validation():
    """Read checkpoint validation scores and match KD to Wiki by step and penalty."""
    import json

    runs = {}
    for k in PENALTIES:
        for stage, name in [
            ("mixed", f"Wiki_R{k}_s42"),
            ("mixed", f"Mixed_R{k}_s42"),
            ("kd", f"Wiki_R{k}_KD_s42"),
        ]:
            file = P / stage / "logs" / f"{name}_validation.jsonl"
            entries = [json.loads(line) for line in file.read_text().splitlines()]
            by_step = {v["step"]: v for v in entries}
            assert sorted(by_step) == list(range(50, 401, 50)), name
            for step, item in by_step.items():
                assert item["n"] == 128
                runs[name, step] = dict(
                    model=name, step=step, balanced=item["ce"], **item["per_domain_ce"]
                )
    export("validation.csv", list(runs.values()))
    out = []
    for k in PENALTIES:
        for step in range(50, 401, 50):
            a = runs[f"Wiki_R{k}_s42", step]
            b = runs[f"Wiki_R{k}_KD_s42", step]
            out.append(
                dict(
                    penalty=k,
                    step=step,
                    **{
                        key: b[key] - a[key]
                        for key in ("balanced", "wiki", "qa", "summary", "instruction")
                    },
                )
            )
    export("validation_kd.csv", out)
