import hashlib
import traceback

from shared.core import load, pilot, status, train
from shared.evaluate import evaluate
from shared.paths import ROOT, dump, read, source_hashes

NAMES = [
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
]


def main():
    """Fit the three masks and evaluate all eleven baseline and recovery states."""
    data = read(ROOT / "prepared.json")
    scores = load(ROOT / "artifacts/taylor.pt")
    assert (ROOT / "stage1.done").exists()
    configpath = ROOT / "protocol.json"
    if not configpath.exists():
        cfg = {
            "model": "Llama-3.2-3B-Instruct",
            "seed": 42,
            "dtype": "bfloat16",
            "ffn_keep_per_layer": 6554,
            "ffn_original": 8192,
            "ffn_deleted_fraction": 1 - 6554 / 8192,
            "layers_1indexed": [7, 14, 21, 27],
            "mask_steps": 200,
            "recovery_steps": 400,
            "effective_batch": 2,
            "sequence_length": 512,
            "prune_samples": 128,
            "recovery_pool_samples": 1024,
            "validation_samples": 64,
            "lora": {
                "rank": 16,
                "alpha": 32,
                "dropout": 0,
                "lr": 2e-4,
                "targets": ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
            },
            "penalties": [
                "diagonal Gaussian KL(current || dense)",
                "biased nonnegative RBF MMD squared",
            ],
            "regularizer_reference": "cached dense hidden distributions; no online teacher; no logits KD",
            "optimizer": "AdamW weight_decay=0 clip_grad_norm=1",
            "mask_lr": 0.01,
            "mask_estimator": "hard top-k forward, sigmoid straight-through gradient, temperature .5",
            "schedule": "20-step warmup then cosine",
            "lambda_grid": [0.01, 0.1, 1.0],
            "pilot_steps": 20,
            "test_groups": NAMES,
            "data_sha256": hashlib.sha256(
                (ROOT / "prepared.json").read_bytes()
            ).hexdigest(),
            "test_generation_max_new_tokens": {"squad": 64, "cnn": 256, "ifeval": 1024},
            "test_generation": "greedy",
            "mmlu": "0-shot, single answer-letter score over A-D",
            "ppl_context": 2048,
            "ppl_stride": 512,
            "shift_domain_samples": 64,
            "shift_positions_per_input": 4,
            "regularizer_positions_per_sequence": 32,
            "source_hashes": source_hashes(),
        }
        dump(configpath, cfg)
    train(data, "P", "0", 0, 200, "P0", score=scores)
    choicespath = ROOT / "hyperparameters.json"
    choices = read(choicespath) if choicespath.exists() else {}
    for kind in ["KL", "MMD"]:
        key = "P" + kind
        if key not in choices:
            choices[key] = pilot(data, "P", kind, scores)
            dump(choicespath, choices)
        train(data, "P", kind, choices[key]["lambda"], 200, key, score=scores)
    p0 = load(ROOT / "artifacts/P0.pt")
    for kind in ["KL", "MMD"]:
        key = "R" + kind
        if key not in choices:
            choices[key] = pilot(data, "R", kind, scores, mask=p0)
            dump(choicespath, choices)
    (ROOT / "hyperparameters.frozen").touch()
    status(
        "hyperparameters_frozen", choices={k: v["lambda"] for k, v in choices.items()}
    )
    evaluate(data, "Dense")
    for p in ["P0", "PKL", "PMMD"]:
        mask = load(ROOT / f"artifacts/{p}.pt")
        evaluate(data, p, mask=mask)
        recovery = ["0", "KL", "MMD"] if p == "P0" else ["0", p[1:]]
        for kind in recovery:
            name = p + "_R" + kind
            lam = 0 if kind == "0" else choices["R" + kind]["lambda"]
            train(data, "R", kind, lam, 400, name, mask=mask)
            evaluate(data, name, mask=mask, adapter=ROOT / "artifacts" / name)
    status("complete", 11, 11)
    (ROOT / "complete").touch()


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        status("failed", error=repr(e), traceback=traceback.format_exc())
        raise
