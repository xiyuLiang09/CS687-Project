import collections
import hashlib
import json
import os

from shared.paths import dump

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from shared.paths import ASSETS, BASE, ROOT, P, fetch_asset, sha

RAW = ROOT / "data"
RAW.mkdir(exist_ok=True)
SEED = 42
MAN = {}


def fetch(name):
    """Fetch a pinned dataset asset and record its provenance."""
    f = fetch_asset(name, RAW)
    MAN[name] = ASSETS[name]
    return f


def parquet(repo, split):
    """Read a pinned benchmark split into row dictionaries."""
    return pq.read_table(
        fetch(repo.replace("/", "_") + "_" + split + ".parquet")
    ).to_pylist()


def stratified(rows, n, key):
    """Sample across five length bins with a fixed seed."""
    rng = np.random.default_rng(SEED)
    parts = np.array_split(sorted(range(len(rows)), key=lambda i: key(rows[i])), 5)
    chosen = []
    for j, part in enumerate(parts):
        chosen.extend(rng.choice(part, n // 5 + (j < n % 5), replace=False).tolist())
    return [rows[i] for i in sorted(chosen)]


def main():
    """Prepare frozen prompts, token blocks and shift samples."""
    if (ROOT / "prepared.json").exists():
        print("PREPARED_ALREADY", flush=True)
        return
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)

    def chat(s):
        """Apply the tokenizer chat template with a generation prompt."""
        return tok.apply_chat_template(
            [{"role": "user", "content": s}], tokenize=True, add_generation_prompt=True
        )

    def fit(prefix, body, suffix="", limit=2048):
        """Shorten the body until the complete prompt fits the context budget."""
        ids = tok.encode(body, add_special_tokens=False)
        while True:
            out = chat(prefix + tok.decode(ids, skip_special_tokens=True) + suffix)
            if len(out) <= limit:
                return out
            ids = ids[: max(1, len(ids) - (len(out) - limit) - 8)]

    data = {
        "seed": SEED,
        "choice_ids": [tok.encode(x, add_special_tokens=False)[0] for x in "ABCD"],
    }
    assert all(len(tok.encode(x, add_special_tokens=False)) == 1 for x in "ABCD")
    for name in ["train", "test"]:
        f = P / f"data/wikitext_{name}.txt"
        MAN["wiki_" + name] = {
            "path": str(f),
            "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
        }
        assert sha(f) == ASSETS["wiki_" + name]["sha256"]
    ids = tok.encode(
        (P / "data/wikitext_train.txt").read_text(), add_special_tokens=False
    )
    starts = np.random.default_rng(SEED).permutation(
        np.arange(0, len(ids) - 512 + 1, 512)
    )
    assert len(starts) >= 1216
    offset = 0
    for name, n in [("prune", 128), ("recovery", 1024), ("validation", 64)]:
        ss = starts[offset : offset + n]
        offset += n
        data[name] = [ids[int(s) : int(s) + 512] for s in ss]
        data[name + "_starts"] = ss.tolist()
    data["wiki_test"] = tok.encode(
        (P / "data/wikitext_test.txt").read_text(), add_special_tokens=False
    )
    allm = parquet("cais/mmlu", "test")
    groups = collections.defaultdict(list)
    for i, r in enumerate(allm):
        groups[r["subject"]].append((i, r))
    assert len(groups) == 57
    data["mmlu"] = []
    rng = np.random.default_rng(SEED)
    for subject in sorted(groups):
        pool = groups[subject]
        for index in sorted(rng.choice(len(pool), 20, replace=False)):
            i, r = pool[index]
            prompt = (
                "Answer the following multiple-choice question. Respond with only the letter A, B, C, or D.\n\n"
                + r["question"]
                + "\n"
                + "\n".join(c + ". " + v for c, v in zip("ABCD", r["choices"]))
            )
            inp = chat(prompt)
            assert len(inp) <= 2048
            data["mmlu"].append(
                {
                    "id": f"mmlu:{subject}:{i}",
                    "subject": subject,
                    "answer": int(r["answer"]),
                    "input_ids": inp,
                }
            )
    sq = json.loads(fetch("squad_dev_v1.1.json").read_text())
    rows = []
    for article in sq["data"]:
        for pi, para in enumerate(article["paragraphs"]):
            for q in para["qas"]:
                rows.append(
                    {
                        "id": q["id"],
                        "group": article["title"] + ":" + str(pi),
                        "context": para["context"],
                        "question": q["question"],
                        "answers": [a["text"] for a in q["answers"]],
                    }
                )
    data["squad"] = [
        {
            "id": r["id"],
            "group": r["group"],
            "answers": r["answers"],
            "input_ids": fit(
                "Answer the question using the passage. Return only the short answer, without explanation.\n\nPassage:\n",
                r["context"],
                "\n\nQuestion: " + r["question"],
            ),
        }
        for r in stratified(rows, 300, lambda r: len(r["context"]))
    ]
    cnn = parquet("abisee/cnn_dailymail", "test")
    data["cnn"] = [
        {
            "id": r["id"],
            "reference": r["highlights"],
            "input_ids": fit(
                "Summarize the following news article in a few concise sentences.\n\n",
                r["article"],
            ),
        }
        for r in stratified(cnn, 150, lambda r: len(r["article"]))
    ]
    package = ROOT / "instruction_following_eval"
    package.mkdir(exist_ok=True)
    (package / "__init__.py").touch()
    from shared.paths import link

    for name in [
        "instructions.py",
        "instructions_registry.py",
        "instructions_util.py",
        "evaluation_lib.py",
    ]:
        link(fetch("ifeval_" + name), package / name)
    rows = [
        json.loads(s)
        for s in fetch("ifeval_inputs.jsonl").read_text().splitlines()
        if s
    ]
    assert len(rows) == 541
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(rows)).tolist()
    selected = []
    covered = set()
    types = set(x for r in rows for x in r["instruction_id_list"])
    while covered != types:
        best = max(
            (i for i in order if i not in selected),
            key=lambda i: len(set(rows[i]["instruction_id_list"]) - covered),
        )
        selected.append(best)
        covered.update(rows[best]["instruction_id_list"])
    selected.extend(i for i in order if i not in selected)
    selected = sorted(selected[:200])
    data["ifeval"] = []
    for i in selected:
        r = rows[i]
        inp = chat(r["prompt"])
        assert len(inp) <= 2048
        data["ifeval"].append({**r, "id": "ifeval:" + str(r["key"]), "input_ids": inp})
    data["shift_inputs"] = {}
    for task in ["mmlu", "squad", "cnn", "ifeval"]:
        ix = np.random.default_rng(SEED).choice(len(data[task]), 64, replace=False)
        data["shift_inputs"][task] = [
            {
                "id": data[task][int(i)]["id"],
                "input_ids": data[task][int(i)]["input_ids"],
            }
            for i in sorted(ix)
        ]
    starts = np.linspace(0, len(data["wiki_test"]) - 512, 64, dtype=int)
    data["shift_inputs"]["wiki"] = [
        {"id": f"wiki:{s}", "input_ids": data["wiki_test"][s : s + 512]}
        for s in starts.tolist()
    ]
    import nltk

    nltk.data.path.insert(0, str(ROOT / "nltk_data"))
    for pkg in ["punkt", "punkt_tab"]:
        assert nltk.download(pkg, download_dir=str(ROOT / "nltk_data"), quiet=True)
    dump(ROOT / "data_manifest.json", MAN)
    dump(ROOT / "prepared.json", data)
    print(
        "DATA_READY",
        json.dumps(
            {
                k: len(data[k])
                for k in [
                    "prune",
                    "recovery",
                    "validation",
                    "mmlu",
                    "squad",
                    "cnn",
                    "ifeval",
                ]
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
