"""All generated assets live under a separate run directory."""

import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
P = Path(os.environ.get("CS687_WORK", REPO / "work")).expanduser().resolve()
ROOT = P / os.environ.get("CS687_STAGE", "shift")
BASE = (
    Path(os.environ.get("LLAMA_MODEL", P / "models" / "Llama-3.2-3B-Instruct"))
    .expanduser()
    .resolve()
)
ASSETS = json.loads((REPO / "configs" / "assets.json").read_text())


def sha(path):
    """Hash a file in bounded memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes():
    """Fingerprint code and configuration using checkout-relative names."""
    return {
        str(f.relative_to(REPO)): sha(f)
        for folder in ("shared", "experiments", "configs")
        for f in sorted((REPO / folder).rglob("*"))
        if f.suffix in (".py", ".json")
    }


def link(source, target):
    """Reuse one existing local asset without copying or replacing it."""
    source = Path(source).resolve(strict=True)
    if target.is_symlink() or target.exists():
        if target.resolve() != source:
            raise ValueError(f"Conflicting asset: {target}")
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    target.symlink_to(source)


def fetch_asset(name, folder):
    """Download a pinned asset atomically and verify both cached and fresh copies."""
    item = ASSETS[name]
    dest = folder / name
    folder.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        with (
            urllib.request.urlopen(item["url"], timeout=180) as response,
            tmp.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
        if sha(tmp) != item["sha256"]:
            raise ValueError(f"Unexpected data for {name}")
        tmp.replace(dest)
    if sha(dest) != item["sha256"]:
        raise ValueError(f"Checksum mismatch for {dest}")
    return dest


def model_hashes(directory=BASE, model="llama"):
    """Check the archived model weights and tokenizer before calibration."""
    expected = json.loads((REPO / "configs" / f"{model}.json").read_text())
    for name, checksum in expected.items():
        if sha(directory / name) != checksum:
            raise ValueError(f"Model revision mismatch: {name}")
    return expected


def inherit(parent, files=(), groups=()):
    """Verify the parent completion marker and link the requested immutable outputs."""
    if not (parent / "complete").is_file():
        raise RuntimeError(f"Run {parent.name} first")
    for f in files:
        link(parent / f, ROOT / f)
    for g in groups:
        link(parent / "results" / g, ROOT / "results" / g)


def result_hashes(parent, groups):
    """Record the identities of all reused measurements."""
    return {
        g: {f.name: sha(f) for f in (parent / "results" / g).glob("*.json*")}
        for g in groups
    }


def read(path):
    """Read one JSON document from disk."""
    return json.loads(Path(path).read_text())


def dump(path, value):
    """Replace a JSON file atomically after validating finite numbers."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)
