import hashlib
import json
import random
import time
import urllib.request

import pyarrow.parquet as pq

from shared.paths import P

ROOT = P / "data"
ROOT.mkdir(exist_ok=True)
SEED = 687
SUBJECTS = {
    "math": ["abstract_algebra", "college_mathematics", "high_school_mathematics"],
    "medicine": ["clinical_knowledge", "professional_medicine", "college_medicine"],
    "humanities_social": ["philosophy", "high_school_us_history", "sociology"],
}
REVISIONS = {
    "cais/mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "Salesforce/wikitext": "b08601e04326c79dfdd32d625aee71d232d685c3",
}
manifest = []


def fetch(repo, path):
    """Fetch a pinned dataset asset and record its provenance."""
    p = ROOT / (repo.replace("/", "_") + "_" + path.replace("/", "_"))
    url = (
        "https://huggingface.co/datasets/"
        + repo
        + "/resolve/"
        + REVISIONS[repo]
        + "/"
        + path
    )
    if not p.exists():
        for i in range(5):
            try:
                print("FETCH", path, flush=True)
                with urllib.request.urlopen(url, timeout=60) as r:
                    b = r.read()
                assert b[:4] == b"PAR1", (path, b[:100])
                p.write_bytes(b)
                break
            except Exception as e:
                print("RETRY", repr(e), flush=True)
                if i == 4:
                    raise
                time.sleep(2)
    manifest.append(
        {
            "repo": repo,
            "revision": REVISIONS[repo],
            "path": path,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
    )
    return pq.read_table(p).to_pylist()


def save(name, rows):
    """Write selected examples as one JSON object per line."""
    (ROOT / (name + ".jsonl")).write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    )


def prepare(wiki_only):
    """Rebuild the text files and, for the pilot, the stratified question splits."""
    if not wiki_only:
        sets = {"mmlu_test": [], "mmlu_validation": [], "mmlu_dev": []}
        for domain, subjects in SUBJECTS.items():
            for subject in subjects:
                for split, n in [("test", 50), ("validation", 10), ("dev", 5)]:
                    rows = fetch(
                        "cais/mmlu", subject + "/" + split + "-00000-of-00001.parquet"
                    )
                    indices = list(range(len(rows)))
                    random.Random(SEED).shuffle(indices)
                    indices = sorted(indices[:n])
                    for i in indices:
                        r = rows[i]
                        sets["mmlu_" + split].append(
                            {
                                **r,
                                "domain": domain,
                                "subject": subject,
                                "source_index": i,
                                "id": subject + "/" + split + "/" + str(i),
                            }
                        )
        for name, rows in sets.items():
            save(name, rows)
        gsm = fetch("openai/gsm8k", "main/test-00000-of-00001.parquet")
        indices = list(range(len(gsm)))
        random.Random(SEED).shuffle(indices)
        save(
            "gsm8k_test",
            [{**gsm[i], "id": "gsm8k/test/" + str(i)} for i in sorted(indices[:128])],
        )
    for split in ["train", "test"]:
        rows = fetch(
            "Salesforce/wikitext",
            "wikitext-2-raw-v1/" + split + "-00000-of-00001.parquet",
        )
        (ROOT / ("wikitext_" + split + ".txt")).write_text(
            "\n\n".join(r["text"] for r in rows if r["text"].strip())
        )
    (ROOT / "manifest.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "files": manifest,
                "selection": "independent Random(687) shuffle per subject/split, retain sorted first n indices",
            },
            indent=2,
        )
    )
    print("DATA_COMPLETE", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--wiki-only", action="store_true")
    prepare(parser.parse_args().wiki_only)
