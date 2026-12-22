"""Run the Llama study or one of the earlier pruning pilots."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

from shared.paths import BASE, REPO, P, link, model_hashes, source_hashes

PRUNER = "128a07d977f9b205d60ab14cfbc6a78f8a8e39d2"
MAIN = ("shift", "fisher", "layers", "mixed", "kd")
PARENTS = {
    "fisher": "shift",
    "layers": "fisher",
    "mixed": "fisher",
    "kd": "mixed",
    "scan": "steering",
    "protect_wanda": "steering",
    "protect_structured": "protect_wanda",
}
STAGES = {
    "shift": (
        "taylor.prepare --wiki-only",
        "shift.prepare",
        "shift.calibrate",
        "shift.run",
    ),
    "fisher": ("fisher.run",),
    "layers": ("layers.run",),
    "mixed": ("mixed.run",),
    "kd": ("kd.run",),
    "steering": ("taylor.prepare", "taylor.run prepare", "steering.run"),
    "scan": ("steering.scan",),
    "protect_wanda": ("protection.wanda",),
    "protect_structured": ("protection.structured",),
    "qwen": (
        "taylor.prepare",
        "qwen.compatibility",
        "qwen.run prepare",
        "qwen.run evaluate --tag dense",
        "qwen.run score",
        "qwen.run prune --ratio 0.1",
        "qwen.run evaluate --tag pruned_10",
        "qwen.run prune --ratio 0.2",
        "qwen.run evaluate --tag pruned_20",
        "qwen.gsm8k",
    ),
    "taylor": (
        "taylor.prepare",
        "taylor.run prepare",
        "taylor.run evaluate --tag dense",
        "taylor.run score",
        "taylor.run prune --ratio 0.2",
        "taylor.run evaluate --tag pruned_20",
        "taylor.run prune --ratio 0.1",
        "taylor.run evaluate --tag pruned_10",
        "taylor.benchmark",
        "taylor.metrics",
        "taylor.patching",
        "taylor.geometry",
        "taylor.distributions",
        "taylor.vectors",
    ),
}


def check(stage):
    """Check the interpreter, CUDA device, model files and pruning library."""
    if sys.version_info[:2] != (3, 12) or not __debug__:
        raise SystemExit("Use Python 3.12 without -O so protocol checks stay enabled.")
    import importlib

    import peft
    import pyarrow
    import torch
    import transformers

    for module in ("nltk", "rouge_score", "langdetect", "immutabledict"):
        importlib.import_module(module)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("A CUDA GPU with BF16 support is required.")
    print(
        torch.cuda.get_device_name(),
        torch.__version__,
        transformers.__version__,
        peft.__version__,
        pyarrow.__version__,
    )
    if stage == "qwen":
        model_hashes(
            Path(os.environ.get("QWEN_MODEL", P / "models/Qwen2.5-1.5B")).expanduser(),
            "qwen",
        )
    else:
        model_hashes()
    vendor = P / "vendor/LLM-Pruner"
    if not (vendor / "LLMPruner").is_dir():
        raise SystemExit(
            f"Install the pinned LLM-Pruner checkout in {vendor}. See README.md."
        )
    git = ["git", "-C", str(vendor)]
    if subprocess.check_output(
        git + ["rev-parse", "HEAD"], text=True
    ).strip() != PRUNER or subprocess.check_output(git + ["status", "--porcelain"]):
        raise SystemExit("Use a clean LLM-Pruner checkout at " + PRUNER)
    from shared.taylor import pruner_imports

    pruner_imports()
    print("Model checksums and LLM-Pruner revision verified.")


def execute(stage):
    """Keep each stage in its own process with a fixed input directory."""
    if stage in PARENTS:
        parent = PARENTS[stage]
        marker = "complete" if parent in MAIN else "RAW_COMPLETE.txt"
        if not (P / parent / marker).is_file():
            raise SystemExit(f"Run python run.py {parent} first.")
    if stage in MAIN:
        folder = P / stage
        folder.mkdir(exist_ok=True)
        stamp = folder / "sources.json"
        hashes = source_hashes()
        if stamp.exists() and json.loads(stamp.read_text()) != hashes:
            raise SystemExit(
                f"Code or configuration changed for {stage}. Use a new CS687_WORK."
            )
        if not stamp.exists():
            stamp.write_text(json.dumps(hashes, indent=2))
        if (folder / "complete").exists():
            print(f"Reusing completed {stage}")
            return
    if stage in ("taylor", "steering", "qwen"):
        for d in ("models", "results", "logs", "data"):
            (P / d).mkdir(exist_ok=True)
            if stage == "qwen":
                (P / "qwen" / d).mkdir(exist_ok=True, parents=True)
        (P / "results/llm_pruner_commit.txt").write_text(PRUNER + "\n")
    env = dict(
        os.environ,
        CS687_STAGE=stage,
        CS687_WORK=str(P),
        LLAMA_MODEL=str(BASE),
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
        TOKENIZERS_PARALLELISM="false",
    )
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(REPO), env.get("PYTHONPATH")])
    )
    if "QWEN_MODEL" in env:
        env["QWEN_MODEL"] = str(Path(env["QWEN_MODEL"]).expanduser().resolve())
    for step in STAGES[stage]:
        if step == "qwen.run prepare":
            for f in (
                "mmlu_test.jsonl",
                "gsm8k_test.jsonl",
                "wikitext_train.txt",
                "wikitext_test.txt",
            ):
                link(P / "data" / f, P / "qwen/data" / f)
        print(f"[{stage}] {step}", flush=True)
        subprocess.run(
            [sys.executable, "-m", *("experiments." + step).split()],
            env=env,
            cwd=P,
            check=True,
        )


def main():
    """Print a dry run or execute the requested stages in dependency order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["main", "check", *STAGES], nargs="?", default="main"
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="List commands without loading models or writing files.",
    )
    args = parser.parse_args()
    stages = MAIN if args.stage == "main" else (args.stage,)
    if args.plan:
        for name in stages:
            print(name, "requires", PARENTS.get(name, "model and pinned dependencies"))
            for step in STAGES.get(name, ()):
                print("  experiments." + step)
        return
    sys.dont_write_bytecode = True
    P.mkdir(parents=True, exist_ok=True)
    with (P / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(args.stage)
        if args.stage != "check":
            for name in stages:
                execute(name)


if __name__ == "__main__":
    main()
