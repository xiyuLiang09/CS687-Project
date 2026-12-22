"""Post-hoc GSM8K format diagnostic; no generation or primary score is changed."""

import hashlib
import json
import re
from decimal import Decimal, InvalidOperation

from shared.paths import P

ROOT = P / "qwen"
out = {
    "purpose": "post-hoc format sensitivity diagnostic after strict marker failures; not a standard GSM8K benchmark score",
    "generation_unchanged": True,
    "regex": r"(-?[$0-9.,]{2,})|(-?[0-9]+)",
    "reference": "https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/gsm8k/gsm8k.yaml",
    "normalization": "take last numeric regex match; remove dollars and commas; strip final periods; Decimal comparison",
    "models": {},
}
for tag in ["dense", "pruned_10", "pruned_20"]:
    path = ROOT / "results" / tag / "gsm8k.json"
    rows = json.loads(path.read_text())
    records = []
    for r in rows:
        found = re.findall(out["regex"], r["generation"])
        answer = next((x for x in found[-1] if x), "") if found else None
        cleaned = (
            answer.replace("$", "").replace(",", "").rstrip(".")
            if answer is not None
            else None
        )
        try:
            correct = cleaned is not None and Decimal(cleaned) == Decimal(r["gold"])
        except InvalidOperation:
            correct = False
        records.append(
            {
                "id": r["id"],
                "extracted": cleaned,
                "gold": r["gold"],
                "correct": int(correct),
            }
        )
    out["models"][tag] = {
        "n": len(rows),
        "accuracy": sum(r["correct"] for r in records) / len(rows),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (ROOT / "results" / tag / "gsm8k_flexible.json").write_text(
        json.dumps(records, indent=2)
    )
(ROOT / "results/gsm8k_format_diagnostic.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2), flush=True)
