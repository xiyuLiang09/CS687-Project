"""Single-block steering using the masks and calibration inputs from the seven-block study."""

import gc
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from experiments.steering import run as b
from shared.paths import dump, read, sha

OLD = b.OUT
ROOT = b.ROOT / "steering_scan"
ROOT.mkdir(exist_ok=True)
START = time.time()
ACTIVE = None
SIZE = 1


def status(phase, **kw):
    """Record progress for the current experiment."""
    x = {
        "phase": phase,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - START,
        "group_size": SIZE,
        **kw,
    }
    dump(ROOT / "status.json", x)
    if ACTIVE is not None:
        dump(ACTIVE / "status.json", x)
    print(json.dumps(x), flush=True)


b.status = status


@torch.inference_mode()
def verify_baseline(model, data, ratio):
    """Check sample predictions and masks against the seven-layer run."""
    rows, h = b.mmlu(model, data["test"][:4], data["choice_ids"], data["pad_id"])
    name = "dense" if ratio is None else "wanda_" + str(round(100 * ratio)) + "_none"
    ref = read(OLD / "results" / name / "test_questions.json")[:4]
    for actual, expected in zip(rows, ref):
        for key in ["id", "pred", "correct", "choice_logits", "answer_nll"]:
            assert actual[key] == expected[key], (name, key)
    result = {"baseline": name, "first_four_questions_exactly_equal": True}
    if ratio is not None:
        total = 0
        zero = 0
        for layer in model.model.layers:
            for module in layer.modules():
                if isinstance(module, torch.nn.Linear):
                    total += module.weight.numel()
                    zero += int((module.weight == 0).sum())
        old = read(
            OLD / "masks" / ("wanda_" + str(round(ratio * 100))) / "complete.json"
        )
        assert total == old["target_weight_count"] and zero == old["target_zero_count"]
        result.update(target_weights=total, zero_weights=zero)
    if ACTIVE is not None:
        dump(ACTIVE / (name + "_reuse_check.json"), result)
    else:
        dump(ROOT / (name + "_reuse_check.json"), result)
    return result


@torch.inference_mode()
def main():
    """Check the original baselines before scanning each of the 28 blocks."""
    global ACTIVE
    protocol = read(OLD / "protocol.json")
    assert sha(Path(b.__file__)) == protocol["script_sha256"]
    assert sha(OLD / "data/prepared.json") == protocol["data_sha256"]
    assert (OLD / "RAW_COMPLETE.txt").is_file()
    assert shutil.disk_usage(ROOT).free > 3 * 2**30
    data = read(OLD / "data/prepared.json")
    reference = b.load_reference(OLD)
    targets = torch.load(OLD / "teacher/calibration.pt", weights_only=True)
    model = b.load()
    verify_baseline(model, data, None)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ACTIVE = ROOT / "group_size_1"
    for folder in ("repairs", "results", "logs"):
        (ACTIVE / folder).mkdir(exist_ok=True, parents=True)
    b.GROUPS = [[i] for i in range(28)]
    count = 2 * len(b.METHODS) * len(b.GROUPS)
    protocol.update(
        group_size=SIZE,
        groups_1based=[[i + 1] for i in range(28)],
        configs=count,
        baseline_reference_directory=str(OLD / "results"),
        script_sha256=sha(__file__),
        uncertainty="Exploratory scan on the previously evaluated prompts.",
    )
    dump(ACTIVE / "protocol.json", protocol)
    for ratio in [0.1, 0.2]:
        model = b.load()
        b.OUT = OLD
        b.prune(model, data, ratio)
        b.OUT = ACTIVE
        verify_baseline(model, data, ratio)
        b.run_repairs(model, data, ratio, targets, reference)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    assert len(list((ACTIVE / "results").glob("*/summary.json"))) == count
    (ACTIVE / "RAW_COMPLETE.txt").write_text(datetime.now(timezone.utc).isoformat())


if __name__ == "__main__":
    main()
