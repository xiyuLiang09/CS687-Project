"""Compare four Fisher weightings at pruning and recovery."""

import csv
import fcntl
import math
import time
import traceback

import numpy as np
import torch

import shared.evaluate as ev
from experiments.fisher.prepare_fisher import KINDS, OLD, prepare
from shared.core import FISHER_LAYERS, load, pilot, status, train
from shared.paths import ROOT, dump, read, sha, source_hashes

GROUPS = [
    n for k in KINDS for n in ["P" + k, "P" + k + "_R0", "P0_R" + k, "P" + k + "_R" + k]
]
OLD_GROUPS = read(OLD / "protocol.json")["test_groups"]


def freeze_protocol():
    """Record calibration settings and validate the source fingerprint on resume."""
    path = ROOT / "protocol.json"
    basecfg = read(OLD / "protocol.json")
    sources = source_hashes()
    config = {
        **basecfg,
        "parent_run": str(OLD),
        "test_groups": GROUPS,
        "reused_groups": OLD_GROUPS,
        "fisher_layers_1indexed": {
            k: [i + 1 for i in v] for k, v in FISHER_LAYERS.items()
        },
        "penalties": KINDS,
        "formal_updates": 5600,
        "pilot_updates": 480,
        "fisher_calibration_count": 128,
        "task_calibration_sha256": sha(ROOT / "task_calibration.json"),
        "task_data_added_only_for_fixed_weights": True,
        "fisher_formula": "mean_layers[mean_positions_channels(Fhat * (h-h_dense)^2)/max(mean_positions_channels(Fhat*h_dense^2),1e-8)]",
        "fisher_weight_normalization": "per-layer raw squared-gradient mean, denominator clamped at 1e-12",
        "reference_positions": 32,
        "penalty_reference": "fixed dense hidden states, no output distillation",
        "source_hashes": sources,
        "primary_comparison_family": {
            "pair_count": 32,
            "metrics_per_pair": 8,
            "total": 256,
            "bootstrap_draws": 20000,
            "holm_family": 256,
        },
        "known_limitations": [
            "single seed 42",
            "Task/Shallow/Deep add 128 labeled calibration questions",
            "Shallow/Deep change constrained layers",
            "old WikiText recovery/test 69-token overlap retained",
            "public benchmark pretraining contamination unknown",
        ],
        "new_run_started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if path.exists():
        old = read(path)
        assert (
            old["data_sha256"] == config["data_sha256"]
            and old["task_calibration_sha256"] == config["task_calibration_sha256"]
        )
        assert old["source_hashes"] == sources, (
            "Source changed after protocol freeze; audit affected results before resuming"
        )
    else:
        dump(path, config)


def summary():
    """Summarize the completed evaluations."""
    rows = []
    groups = {}
    for name in OLD_GROUPS + GROUPS:
        p = ROOT / "results" / name / "capabilities.json"
        if not p.exists():
            continue
        cap = read(p)
        r = {
            "name": name,
            "reused": name in OLD_GROUPS,
            "complete": (p.parent / "done.json").exists(),
        }
        for task, metrics in cap.items():
            for key, val in metrics.items():
                if isinstance(val, (int, float)) and key not in [
                    "n",
                    "tokens",
                    "windows",
                    "instruction_count",
                ]:
                    r[task + "_" + key] = val
        s = p.parent / "shift.json"
        if s.exists():
            shifts = read(s)
            for metric in [
                "gaussian_kl",
                "mmd2",
                "nmse",
                "linear_cka",
                "mean_shift",
                "std_shift",
            ]:
                r["shift_all28_" + metric] = float(
                    np.mean([x[metric] for v in shifts.values() for x in v])
                )
        rows.append(r)
        groups[name] = r
    complete = sum(r["complete"] for r in rows if not r["reused"])
    dump(
        ROOT / "summary.json",
        {
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "completed_new_groups": complete,
            "total_new_groups": 16,
            "reused_groups": 11,
            "groups": groups,
            "caveat": "Seed42 exploratory; complete flag required for full-arm interpretation.",
        },
    )
    keys = ["name", "reused", "complete"] + sorted(
        set(k for r in rows for k in r) - {"name", "reused", "complete"}
    )
    with open(ROOT / "summary.csv.tmp", "w") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (ROOT / "summary.csv.tmp").replace(ROOT / "summary.csv")


def check_final(data):
    """Verify samples, checkpoint steps, finite values and unchanged controls."""
    out = {}
    tasks = ["mmlu", "wiki", "squad", "cnn", "ifeval"]
    baseline = {
        t: {r["id"] for r in ev.records(OLD / "results/Dense" / f"{t}.jsonl")}
        for t in tasks
    }
    for name in GROUPS:
        d = ROOT / "results" / name
        read(d / "done.json")
        counts = {}
        for task in tasks:
            rows = ev.records(d / f"{task}.jsonl")
            assert {r["id"] for r in rows} == baseline[task] and len(rows) == len(
                baseline[task]
            )
            aggregate = ev.aggregate(task, rows)
            saved = read(d / "capabilities.json")[task]
            for k, v in aggregate.items():
                if isinstance(v, (int, float)):
                    assert math.isfinite(v) and abs(v - saved[k]) < 1e-9, (
                        name,
                        task,
                        k,
                    )
            counts[task] = len(rows)
        shifts = read(d / "shift.json")
        assert set(shifts) == set(data["shift_inputs"])
        for values in shifts.values():
            assert len(values) == 28
            assert all(
                math.isfinite(row[k])
                for row in values
                for k in [
                    "mmd2",
                    "gaussian_kl",
                    "nmse",
                    "linear_cka",
                    "mean_shift",
                    "std_shift",
                ]
            )
        ck = load(ROOT / "checkpoints" / f"{name}.pt")
        assert ck["step"] == (400 if "_R" in name else 200)
        vs = (
            ck["parameters"].values()
            if isinstance(ck["parameters"], dict)
            else ck["parameters"]
        )
        assert all(torch.isfinite(v).all() for v in vs)
        out[name] = {"counts": counts, "checkpoint_step": ck["step"], "shift_rows": 140}
        del ck
    prior = read(ROOT / "audit/reuse_preflight.json")
    for name, files in prior["old_results_hashes"].items():
        for f, h in files.items():
            assert sha(OLD / "results" / name / f) == h, "Old result modified"
    assert sha(ROOT / "prepared.json") == read(ROOT / "protocol.json")["data_sha256"]
    dump(
        ROOT / "audit/final_counts.json",
        {"groups": out, "all_passed": True, "old_results_unchanged": True},
    )


def main():
    """Run four matched paths for each Fisher estimator."""
    status("preparing_fisher_run")
    prepare()
    freeze_protocol()
    data = read(ROOT / "prepared.json")
    scores = load(ROOT / "artifacts/taylor.pt")
    p0 = load(ROOT / "artifacts/P0.pt")
    choicespath = ROOT / "hyperparameters.json"
    choices = read(choicespath) if choicespath.exists() else {}
    for kind in KINDS:
        for stage in ["P", "R"]:
            key = stage + kind
            if key not in choices:
                choices[key] = pilot(
                    data, stage, kind, scores, p0 if stage == "R" else None
                )
                dump(choicespath, choices)
    (ROOT / "hyperparameters.frozen").touch()
    status(
        "hyperparameters_frozen", choices={k: v["lambda"] for k, v in choices.items()}
    )
    summary()
    for kind in KINDS:
        pruning = "P" + kind
        train(
            data, "P", kind, choices["P" + kind]["lambda"], 200, pruning, score=scores
        )
        mask = load(ROOT / "artifacts" / f"{pruning}.pt")
        ev.LAYERS = FISHER_LAYERS[kind]
        ev.evaluate(data, pruning, mask=mask)
        summary()
        branches = [
            (pruning + "_R0", mask, "0"),
            ("P0_R" + kind, p0, kind),
            (pruning + "_R" + kind, mask, kind),
        ]
        for name, ms, rkind in branches:
            train(
                data,
                "R",
                rkind,
                0 if rkind == "0" else choices["R" + kind]["lambda"],
                400,
                name,
                mask=ms,
            )
            ev.LAYERS = FISHER_LAYERS[kind]
            ev.evaluate(data, name, mask=ms, adapter=ROOT / "artifacts" / name)
            summary()
    check_final(data)
    status("complete", 16, 16)
    (ROOT / "complete").touch()
    summary()


if __name__ == "__main__":
    lock = open(ROOT / "runner.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("A Fisher runner already holds the lock")
    try:
        main()
    except BaseException as e:
        status("failed", error=repr(e), traceback=traceback.format_exc())
        raise
