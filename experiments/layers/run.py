"""Test depth bands and the two block 27 to 28 swaps from P0."""

import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import shared.evaluate as ev
from experiments.layers.calibrate import NEW, OLD, C, estimate, prepare_middle, refs
from shared.core import base, load, model, status, train
from shared.paths import ROOT, dump, inherit, read, result_hashes, sha, source_hashes


def preflight():
    """Verify the inherited data, checkpoints and experiment settings."""
    inherit(
        OLD,
        [
            "prepared.json",
            "task_calibration.json",
            "artifacts/stats.pt",
            "artifacts/P0.pt",
        ],
        C["controls"],
    )
    identity = {
        "parent_hashes": result_hashes(OLD, C["controls"]),
        "source_hashes": source_hashes(),
        "data_sha256": sha(ROOT / "prepared.json"),
        "p0_sha256": sha(ROOT / "artifacts/P0.pt"),
    }
    assert identity["source_hashes"] == read(OLD / "protocol.json")["source_hashes"]
    path = ROOT / "protocol.json"
    if path.exists():
        assert read(path) == identity
    else:
        dump(path, identity)


def resume_logs(name):
    """Align the training log with the latest complete checkpoint."""
    p = ROOT / "checkpoints" / (name + ".pt")
    step = load(p)["step"] if p.exists() else 0
    for which in ["train", "validation"]:
        f = ROOT / "logs" / f"{name}_{which}.jsonl"
        if f.exists():
            rows = ev.records(f)
            keep = [r for r in rows if r["step"] <= step]
            if len(rows) > len(keep):
                dump(
                    ROOT / "audit" / f"{name}_{which}_retry_{time.time_ns()}.json",
                    rows[len(keep) :],
                )
                tmp = f.with_suffix(".tmp")
                tmp.write_text("".join(json.dumps(x) + "\n" for x in keep))
                tmp.replace(f)


@torch.inference_mode()
def diagnostic(m, data, name):
    # Last token for the fixed 64 MMLU shift examples. The final norm and lm_head are frozen.
    """Compare the last block and answer logits on the fixed MMLU inputs."""
    dest = ROOT / "audit" / f"{name}_output.json"
    if dest.exists():
        return
    ids = [r["id"] for r in data["shift_inputs"]["mmlu"]]
    truth = {r["id"]: r["answer"] for r in data["mmlu"]}

    def last(n):
        """Select the last sampled token from each final-block representation."""
        return (
            load(ROOT / "results" / n / "shift_mmlu.pt")[27, 3::4].contiguous().cuda()
        )

    a, b = last("Dense"), last(name)
    assert a.shape == b.shape == (64, 3072)
    norm = base(m).model.norm
    head = base(m).lm_head
    assert not any(p.requires_grad for p in head.parameters())
    x, y = norm(a), norm(b)
    klval = []
    margins = []
    for j in range(0, 64, 8):
        t = head(x[j : j + 8]).float()
        s = head(y[j : j + 8]).float()
        klval += (
            F.kl_div(
                s.log_softmax(-1), t.log_softmax(-1), log_target=True, reduction="none"
            )
            .sum(-1)
            .tolist()
        )
        for i, row in enumerate(s[:, data["choice_ids"]].tolist()):
            key = ids[j + i]
            correct = truth[key]
            margins.append(
                row[correct] - max(v for k, v in enumerate(row) if k != correct)
            )

    def err(t, s):
        """Return squared prediction error relative to the reference energy."""
        return float((t.float() - s.float()).square().sum() / t.float().square().sum())

    dump(
        dest,
        dict(
            name=name,
            n=64,
            temperature=1,
            position="last token, fixed MMLU shift prompts",
            pre_rms_nmse=err(a, b),
            post_rms_nmse=err(x, y),
            output_kl_dense_to_model=float(np.mean(klval)),
            mean_margin=float(np.mean(margins)),
            examples=[
                dict(id=k, margin=v, kl=z) for k, v, z in zip(ids, margins, klval)
            ],
        ),
    )


def final(data):
    """Check layer placement, example IDs and training records for each arm."""
    baseline = {
        task: {
            r["id"]
            for r in (
                json.loads(line)
                for line in (ROOT / "results/Dense" / f"{task}.jsonl")
                .read_text()
                .splitlines()
            )
        }
        for task in ["mmlu", "wiki", "squad", "cnn", "ifeval"]
    }
    assert [len(s) for s in baseline.values()] == [1140, 562, 300, 150, 200]
    proof = {}
    for kind in NEW:
        n = "P0_R" + kind
        p = ROOT / "results" / n
        ck = load(ROOT / "checkpoints" / f"{n}.pt")
        assert ck["step"] == 400 and all(
            torch.isfinite(v).all() for v in ck["parameters"].values()
        )
        del ck
        loss = ev.records(ROOT / "logs" / f"{n}_train.jsonl")
        assert [r["step"] for r in loss] == list(range(1, 401))
        assert all(
            all(math.isfinite(v) for v in r.values())
            and abs(r["total_loss"] - r["ce"] - 0.01 * r["scale"] * r["raw_shift"])
            < 1e-6
            for r in loss
        )
        cap = read(p / "done.json")["capabilities"]
        for task, idx in baseline.items():
            rows = ev.records(p / f"{task}.jsonl")
            assert {r["id"] for r in rows} == idx and len(rows) == len(idx)
            for k, v in ev.aggregate(task, rows).items():
                if isinstance(v, (float, int)):
                    assert math.isfinite(v) and abs(cap[task][k] - v) < 1e-8
        assert (
            cap["wiki"]["tokens"] == 288935
            and cap["ifeval"]["instruction_count"] == 317
        )
        sh = read(p / "shift.json")
        assert len(sh) == 5 and set(sh) == set(data["shift_inputs"])
        for rows in sh.values():
            assert (
                len(rows) == 28
                and [r["layer_1indexed"] for r in rows if r["constrained"]]
                == C["layers"][kind]
            )
            assert all(
                math.isfinite(r[k])
                for r in rows
                for k in [
                    "mmd2",
                    "gaussian_kl",
                    "nmse",
                    "linear_cka",
                    "mean_shift",
                    "std_shift",
                ]
            )
        proof[n] = dict(
            steps=400,
            loss_rows=len(loss),
            counts={k: len(v) for k, v in baseline.items()},
            shift_count=840,
        )
    preflight()
    dump(ROOT / "audit/final.json", dict(verified=proof, unchanged_controls=True))


def main():
    """Compare the two middle bands and two final-block substitutions."""
    preflight()
    data = read(ROOT / "prepared.json")
    p0 = load(ROOT / "artifacts/P0.pt")
    estimate(data)
    prepare_middle(data)
    for kind, layers in NEW.items():
        n = "P0_R" + kind
        ev.LAYERS = layers
        resume_logs(n)
        train(
            data, "R", kind, C["fixed_lambda"], 400, n, mask=p0, reference_loader=refs
        )
        ev.evaluate(data, n, mask=p0, adapter=ROOT / "artifacts" / n)
    # Only the original norm and output head are needed for the diagnostic.
    m = model()
    for name in C["controls"] + ["P0_R" + kind for kind in NEW]:
        diagnostic(m, data, name)
    final(data)
    status("complete", 4, 4)
    (ROOT / "complete").touch()


if __name__ == "__main__":
    main()
