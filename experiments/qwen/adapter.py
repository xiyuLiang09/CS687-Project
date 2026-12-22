"""Qwen2.5-1.5B: official LLM-Pruner first-order Taylor FFN adapter."""

import os
import pathlib

from shared.paths import P
from shared.taylor import prune_ffn, setup

os.environ["TOKENIZERS_PARALLELISM"] = "false"


ROOT = P / "qwen"
BASE = pathlib.Path(os.environ.get("QWEN_MODEL", P / "models/Qwen2.5-1.5B"))

setup()


def prune(ratio):
    """Prune Qwen FFNs while retaining the tied embedding and output head."""
    prune_ffn(ROOT, BASE, ratio, tied=True)
