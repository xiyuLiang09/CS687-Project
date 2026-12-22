"""Rebuild Table B2 from the four seven-block interventions at each sparsity."""

from statistics import fmean

from analysis.paired import holm, mcnemar
from analysis.results import export
from shared.paths import P, read


def load_run(name):
    """Load one complete held-out evaluation in question and block order."""
    folder = P / "steering" / "results" / name
    questions = read(folder / "test_questions.json")
    shift = read(folder / "test_shift.json")
    assert len(questions) == len({q["id"] for q in questions}) == 1446
    assert [r["layer"] for r in shift] == list(range(1, 29))
    return questions, [r["mmd2_v"] for r in shift]


def main():
    """Adjust all 16 tests per sparsity, including the random controls."""
    results = []
    for ratio in [10, 20]:
        base, dist = load_run(f"wanda_{ratio}_none")
        family = []
        for method in ("mean", "moment", "paired", "random_mean"):
            for band in range(4):
                questions, d = load_run(f"wanda_{ratio}_{method}_g{band + 1}")
                assert [(r["id"], r["gold"]) for r in questions] == [
                    (r["id"], r["gold"]) for r in base
                ]
                diff = [y["correct"] - x["correct"] for x, y in zip(base, questions)]
                start = band * 7
                local = fmean(d[start : start + 7]) - fmean(dist[start : start + 7])
                family.append(
                    dict(
                        sparsity_pct=ratio,
                        method=method,
                        start=start + 1,
                        end=start + 7,
                        accuracy_pp=100 * fmean(diff),
                        delta_mmd2=local,
                        corrected=diff.count(1),
                        lost=diff.count(-1),
                        p_raw=mcnemar(diff.count(1), diff.count(-1)),
                    )
                )
        holm(family, "holm_p")
        results.extend(family)
    export("steering.csv", results)


if __name__ == "__main__":
    main()
