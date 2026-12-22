"""Freeze grouped train/validation data, unchanged evaluation, and dense caches."""

import bisect
import collections
import hashlib
import importlib.metadata as metadata
import json
import re
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from shared.core import (
    DOMAINS,
    Capture,
    cleanup,
    hidden,
    load,
    model,
    positions,
    save,
    status,
)
from shared.paths import (
    BASE,
    REPO,
    ROOT,
    P,
    dump,
    fetch_asset,
    inherit,
    model_hashes,
    read,
    result_hashes,
    sha,
    source_hashes,
)

OLD = P / "shift"
FISHER = P / "fisher"
CFG = read(REPO / "configs/mixed.json")


def preflight():
    """Verify the inherited data, checkpoints and experiment settings."""
    inherit(FISHER, ["artifacts/fisher_Flm.pt"])
    inherit(OLD, ["artifacts/P0.pt", "artifacts/stats.pt"], ["Dense", "P0"])
    assert sha(OLD / "prepared.json") == read(OLD / "protocol.json")["data_sha256"]
    assert read(FISHER / "protocol.json")["source_hashes"] == source_hashes()
    fetch_asset("databricks-dolly-15k.jsonl", ROOT / "data")
    assert len(load(ROOT / "artifacts/P0.pt")) == 28
    weights = load(ROOT / "artifacts/fisher_Flm.pt")["normalized"]
    assert (
        weights.shape == (4, 3072)
        and torch.isfinite(weights).all()
        and (weights >= 0).all()
    )
    versions = {
        k: metadata.version(k)
        for k in [
            "torch",
            "transformers",
            "peft",
            "numpy",
            "pyarrow",
            "nltk",
            "rouge-score",
            "langdetect",
            "accelerate",
        ]
    }
    stamp = {
        "versions": versions,
        "model_hashes": model_hashes(),
        "old_result_hashes": result_hashes(OLD, ["Dense", "P0"]),
    }
    path = ROOT / "audit/preflight.json"
    if path.exists():
        assert read(path) == stamp
    else:
        dump(path, stamp)


def windows(seq, k=32):
    """Enumerate contiguous token windows for overlap checks."""
    a = np.asarray(seq, dtype=np.int32)
    for j in range(len(a) - k + 1):
        yield hashlib.blake2b(a[j : j + k].tobytes(), digest_size=16).digest()


def norm(s):
    """Normalize MMLU questions for exact comparison."""
    return " ".join(re.findall(r"\w+", s.lower()))


def prepare_data():
    """Build matched WikiText and mixed training pools with shared validation."""
    dest = ROOT / "prepared.json"
    if dest.exists():
        assert sha(dest) == read(ROOT / "audit/data_manifest.json")["prepared_sha256"]
        return read(dest)
    status("prepare_mixed_data")
    old = read(OLD / "prepared.json")
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    heldseq = [old["wiki_test"]] + [
        r["input_ids"] for task in ["mmlu", "squad", "cnn", "ifeval"] for r in old[task]
    ]
    heldseq += [
        tok.encode(r["reference"], add_special_tokens=False) for r in old["cnn"]
    ]
    blocked = set()
    for ids in heldseq:
        blocked.update(windows(ids))
    from experiments.mixed.decontam import LexicalAudit

    lexical_texts = [
        (f"eval:{i}", tok.decode(x, skip_special_tokens=True))
        for i, x in enumerate(heldseq[1:])
    ]
    lexical_texts += [
        (
            f"wiki_test:{j}",
            tok.decode(old["wiki_test"][j : j + 512], skip_special_tokens=True),
        )
        for j in range(0, len(old["wiki_test"]), 384)
    ]
    lexical = LexicalAudit(lexical_texts)
    contamination_cache = {}

    def contaminated(ids):
        """Check a token block against held-out benchmark text."""
        key = hashlib.sha256(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest()
        if key not in contamination_cache:
            contamination_cache[key] = any(w in blocked for w in windows(ids)) or bool(
                lexical.reason(tok.decode(ids, skip_special_tokens=True))
            )
        return contamination_cache[key]

    reject = collections.Counter()
    # Preserve original Wiki blocks wherever possible; group held-out validation by article.
    source = OLD.parent / "data/wikitext_train.txt"
    text = source.read_text()
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    headings = [
        m.start()
        for m in re.finditer(r"^\s*= [^=\n][^\n]*? =\s*$", text, re.M)
        if m.group().count("=") == 2
    ]
    if not headings or headings[0] > 0:
        headings = [0] + headings

    def articles(start):
        """Identify the source articles covered by a WikiText block."""
        return {
            bisect.bisect_right(headings, offsets[j][0]) - 1
            for j in [start, min(start + 511, len(ids) - 1)]
        }

    old_starts = old["recovery_starts"]
    prune_starts = set(old["prune_starts"])
    old_val = set(old["validation_starts"])
    wiki = []
    wmeta = []
    seen = set()
    candidates = old_starts + [
        int(x)
        for x in np.random.default_rng(42).permutation(
            np.arange(0, len(ids) - 511, 512)
        )
        if int(x) not in set(old_starts)
    ]
    for s in candidates:
        if s in prune_starts or s in old_val or s in seen:
            continue
        seq = ids[s : s + 512]
        if contaminated(seq):
            reject["wiki_heldout_exact_or_near"] += 1
            continue
        wiki.append(seq)
        wmeta.append(
            {"source": "WikiText_train", "start": s, "articles": sorted(articles(s))}
        )
        seen.add(s)
        if len(wiki) == 1024:
            break
    assert len(wiki) == 1024
    for seq, meta in zip(wiki, wmeta):
        if meta["start"] in old_starts:
            assert seq == old["recovery"][old_starts.index(meta["start"])]
    used_articles = set().union(
        *(set(m["articles"]) for m in wmeta), *(articles(s) for s in prune_starts)
    )
    vwiki = []
    vwmeta = []
    for s in np.random.default_rng(687).permutation(np.arange(0, len(ids) - 511, 512)):
        s = int(s)
        seq = ids[s : s + 512]
        if articles(s) & used_articles or contaminated(seq):
            continue
        vwiki.append(seq)
        vwmeta.append(
            {"source": "WikiText_train", "start": s, "articles": sorted(articles(s))}
        )
        if len(vwiki) == 32:
            break
    assert len(vwiki) == 32, "Not enough article-disjoint Wiki validation blocks"
    source_offsets = offsets
    del enc
    # Union identical nonempty contexts or instructions across Dolly categories before splitting.
    raw = ROOT / "data/databricks-dolly-15k.jsonl"
    rows = [json.loads(s) for s in raw.read_text().splitlines() if s]
    parents = list(range(len(rows)))

    def root(i):
        """Find the representative of a connected duplicate group."""
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seenkeys = {}
    for i, r in enumerate(rows):
        for field in ["context", "instruction"]:
            n = norm(r[field])
            if not n:
                continue
            key = (field, n)
            if key in seenkeys:
                parents[root(i)] = root(seenkeys[key])
            else:
                seenkeys[key] = i
    groups = collections.defaultdict(list)
    fullmmlu = OLD / "data/cais_mmlu_test.parquet"
    import pyarrow.parquet as pq

    questions = {norm(r["question"]) for r in pq.read_table(fullmmlu).to_pylist()}
    squad_raw = read(OLD / "data/squad_dev_v1.1.json")
    questions.update(
        norm(q["question"])
        for article in squad_raw["data"]
        for para in article["paragraphs"]
        for q in para["qas"]
    )
    questions.update(norm(r["prompt"]) for r in old["ifeval"])
    for i, r in enumerate(rows):
        if norm(r["instruction"]) in questions:
            reject["dolly_eval_question_or_instruction"] += 1
            continue
        dom = (
            "qa"
            if r["category"] in ["open_qa", "closed_qa", "general_qa"]
            else "summary"
            if r["category"] == "summarization"
            else "instruction"
        )
        u = r["instruction"] + ("\n\n" + r["context"] if r["context"] else "")
        seq = tok.apply_chat_template(
            [
                {"role": "user", "content": u},
                {"role": "assistant", "content": r["response"]},
            ],
            tokenize=True,
            add_generation_prompt=False,
        )
        if contaminated(seq):
            reject["dolly_heldout_exact_or_near"] += 1
            continue
        # Also prevent cross-source training/validation overlap after choosing Wiki validation.
        groups[root(i)].append({"id": i, "domain": dom, "ids": seq, "group": root(i)})
    keys = sorted(groups)
    np.random.default_rng(42).shuffle(keys)
    valgroups = set()
    vcounts = collections.Counter()
    for g in keys:
        counts = collections.Counter()
        for r in groups[g]:
            counts[r["domain"]] += len(r["ids"])
        if any(vcounts[d] < 32 * 512 and counts[d] for d in DOMAINS[1:]):
            valgroups.add(g)
            vcounts.update(counts)
        if all(vcounts[d] >= 32 * 512 for d in DOMAINS[1:]):
            break
    assert all(vcounts[d] >= 32 * 512 for d in DOMAINS[1:])

    def pack(domain, isval, n, exclude_windows=None):
        """Tokenize and pack examples from one domain into fixed-length blocks."""
        stream = []
        spans = []
        for g in keys:
            if (g in valgroups) != isval:
                continue
            for r in groups[g]:
                if r["domain"] == domain:
                    begin = len(stream)
                    stream.extend(r["ids"])
                    spans.append((begin, len(stream), r["id"], g))
        assert len(stream) >= n * 512, (domain, isval, len(stream), n)
        blocks = []
        meta = []
        for j in range(len(stream) // 512):
            seq = stream[j * 512 : (j + 1) * 512]
            if contaminated(seq) or (
                exclude_windows is not None
                and any(w in exclude_windows for w in windows(seq))
            ):
                reject["packed_" + domain + "_overlap"] += 1
                continue
            members = [
                {"id": i, "group": g}
                for a, b, i, g in spans
                if a < (j + 1) * 512 and b > j * 512
            ]
            blocks.append(seq)
            meta.append(
                {
                    "source": "Dolly",
                    "domain": domain,
                    "members": members,
                    "stream_start": j * 512,
                }
            )
            if len(blocks) == n:
                break
        assert len(blocks) == n, (domain, isval, "too few clean blocks")
        return blocks, meta

    train = {"wiki": wiki}
    tmeta = {"wiki": wmeta}
    valid = {"wiki": vwiki}
    vmeta = {"wiki": vwmeta}
    for dom in DOMAINS[1:]:
        valid[dom], vmeta[dom] = pack(dom, True, 32)
    valblocks = [r for dom in DOMAINS for r in valid[dom]]
    # Exact-token validation exclusion applies to every new recovery block.
    val_windows = set()
    for seq in valblocks:
        val_windows.update(windows(seq))
    for dom, n in [("qa", 205), ("summary", 205), ("instruction", 204)]:
        train[dom], tmeta[dom] = pack(dom, False, n, val_windows)
    # Refill any cross-source Wiki/Dolly overlap before freezing the matched pool.
    clean = []
    cm = []
    for seq, meta in zip(train["wiki"], tmeta["wiki"]):
        if any(w in val_windows for w in windows(seq)):
            reject["wiki_validation_overlap"] += 1
            continue
        clean.append(seq)
        cm.append(meta)
    valarts = set().union(*(set(m["articles"]) for m in vwmeta))
    existing = {m["start"] for m in cm}
    for s0 in candidates:
        if len(clean) == 1024:
            break
        if s0 in existing or s0 in prune_starts or s0 in old_val:
            continue
        # offsets were released, derive the source article from tokenized prefix boundaries.
        start_char = source_offsets[s0][0]
        end_char = source_offsets[min(s0 + 511, len(ids) - 1)][0]
        arts = {bisect.bisect_right(headings, x) - 1 for x in [start_char, end_char]}
        seq = ids[s0 : s0 + 512]
        if (
            arts & valarts
            or contaminated(seq)
            or any(w in val_windows for w in windows(seq))
        ):
            continue
        clean.append(seq)
        cm.append({"source": "WikiText_train", "start": s0, "articles": sorted(arts)})
        existing.add(s0)
    assert len(clean) == 1024
    train["wiki"] = clean
    tmeta["wiki"] = cm
    for dom in DOMAINS:
        for seq in train[dom]:
            assert not contaminated(seq) and not any(
                w in val_windows for w in windows(seq)
            )
    # A single fixed 800-block subset for both seeds; only order/LoRA init vary.
    perm = np.random.default_rng(42).permutation(1024).tolist()
    wiki = [train["wiki"][i] for i in perm]
    wm = [tmeta["wiki"][i] for i in perm]
    selected = {"wiki": wiki[:410], **{d: train[d] for d in DOMAINS[1:]}}
    selected_meta = {"wiki": wm[:410], **{d: tmeta[d] for d in DOMAINS[1:]}}
    mixed = []
    mm = []
    md = []
    for d, n in [("wiki", 320), ("qa", 160), ("summary", 160), ("instruction", 160)]:
        mixed.extend(selected[d][:n])
        mm.extend(selected_meta[d][:n])
        md.extend([d] * n)
    for d, n in [("wiki", 320), ("qa", 160), ("summary", 160), ("instruction", 160)]:
        mixed.extend(selected[d][n:])
        mm.extend(selected_meta[d][n:])
        md.extend([d] * (len(selected[d]) - n))
    assert len(mixed) == 1024
    data = {
        k: old[k]
        for k in [
            "choice_ids",
            "wiki_test",
            "mmlu",
            "squad",
            "cnn",
            "ifeval",
            "shift_inputs",
        ]
    }
    data.update(
        seed=42,
        Wiki=wiki,
        Mixed=mixed,
        validation=valblocks,
        validation_domains=[d for d in DOMAINS for _ in range(32)],
        mixed_domains=md,
    )
    orders = {}
    for s in CFG["training_seeds"]:
        rng = np.random.default_rng(s)
        worder = rng.permutation(800).tolist()
        bydom = {
            d: rng.permutation([i for i, d0 in enumerate(md[:800]) if d0 == d]).tolist()
            for d in DOMAINS
        }
        mixorder = []
        for j in range(160):
            chunk = [
                bydom["wiki"][2 * j],
                bydom["wiki"][2 * j + 1],
                bydom["qa"][j],
                bydom["summary"][j],
                bydom["instruction"][j],
            ]
            rng.shuffle(chunk)
            mixorder.extend(chunk)
        orders[str(s)] = {"Wiki": worder, "Mixed": mixorder}
        assert collections.Counter(md[i] for i in mixorder[:100]) == {
            "wiki": 40,
            "qa": 20,
            "summary": 20,
            "instruction": 20,
        }
    data["orders"] = orders
    dump(dest, data)
    manifest = {
        "dolly_revision": CFG["dolly_revision"],
        "dolly_sha256": sha(raw),
        "dolly_records": len(rows),
        "wiki_source_sha256": sha(source),
        "prepared_sha256": sha(dest),
        "rejected": dict(reject),
        "train_metadata": {"Wiki": wm, "Mixed": mm},
        "validation_metadata": vmeta,
        "formal_blocks": 800,
        "pool_blocks": 1024,
        "formal_input_tokens": 409600,
        "formal_ce_targets": 408800,
        "formal_domain_targets": {
            "Wiki": {"wiki": 408800},
            "Mixed": {
                "wiki": 163520,
                "qa": 81760,
                "summary": 81760,
                "instruction": 81760,
            },
        },
        "fixed_samples_across_seeds": True,
        "ce": "all noninitial next-token positions, including user/assistant headers and separator tokens; no padding",
        "packing": "domain-specific concatenation of complete chat examples then consecutive 512-token blocks; tail dropped, examples can cross block boundaries",
        "dedup": "32-token exact match plus normalized 13-word and 5-gram containment >=0.5 lexical near-duplicate filtering against fixed eval inputs, CNN references, full Wiki test; Dolly normalized instructions vs full MMLU test, SQuAD dev, and frozen IFEval prompts; union same Dolly context/instruction before split; Wiki validation article-disjoint from recovery and old prune; final train-vs-validation exact32 check",
        "limitations": [
            "not semantic or pretraining decontamination",
            "Dolly source reuse may remain below exact-match threshold",
            "P0, Fisher, and standardization retain old calibration information; only recovery data cleaned",
            "former 69-token recovery/test overlap removed from new recovery pool",
            "previously inspected test suite makes follow-up exploratory",
        ],
    }
    manifest["lexical_audit"] = lexical.report()
    manifest["test_overlap_audit"] = {
        "new_recovery_blocks_checked": len(wiki) + len(mixed),
        "exact32_or_lexical_near_hits": 0,
        "passed": True,
    }
    dump(ROOT / "audit/data_manifest.json", manifest)
    status(
        "data_frozen",
        800,
        800,
        counts={"Wiki": len(wiki), "Mixed": len(mixed), "validation": len(valblocks)},
        rejected=dict(reject),
    )
    return data


def references(data):
    """Cache Dense activations for the training and validation splits."""
    m = None
    c = None
    for split in ["Wiki", "Mixed", "validation"]:
        path = ROOT / f"artifacts/ref_{split}.pt"
        if path.exists():
            h = load(path)
            assert (
                h.shape == (len(data[split]), 4, 32, 3072) and torch.isfinite(h).all()
            )
            del h
            continue
        if m is None:
            m = model()
            c = Capture(m)
        values = []
        t = time.time()
        for j, row in enumerate(data[split]):
            c.pos = positions(512)
            with torch.inference_mode():
                hidden(m, torch.tensor([row], device="cuda"))
                values.append(c.tensor().cpu())
            if (j + 1) % 32 == 0:
                status(
                    "dense_reference_" + split,
                    j + 1,
                    len(data[split]),
                    seconds_per_item=(time.time() - t) / (j + 1),
                )
        h = torch.cat(values)
        assert h.shape == (len(data[split]), 4, 32, 3072) and torch.isfinite(h).all()
        save(path, h)
        del values, h
    if c:
        c.close()
    if m is not None:
        del c, m
    cleanup()


def prepare():
    """Build fixed inputs and record their selection protocol."""
    for d in ["audit", "data"]:
        (ROOT / d).mkdir(exist_ok=True)
    preflight()
    data = prepare_data()
    references(data)
    return data
