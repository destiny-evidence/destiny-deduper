"""
Shared paths, settings and text helpers for the reproduction scripts.

Locations can be changed with environment variables; the defaults are the folders next to this file:

- `DESTINY_REPRODUCTION_DATA`: where the data files and their unpacked folders are (default `reproduction/data`);
- `DESTINY_REPRODUCTION_OUT`: where outputs are written (default `reproduction/out`).

The legacy decision threshold is read from the trial package's own `deduper-configuration.json`, the record of
what destiny-repository ran, so it is not repeated here.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = (
    Path(os.environ.get("DESTINY_REPRODUCTION_DATA", HERE / "data"))
    .expanduser()
    .resolve()
)
OUT = (
    Path(os.environ.get("DESTINY_REPRODUCTION_OUT", HERE / "out"))
    .expanduser()
    .resolve()
)

TRIAL = DATA / "trial"
EVAL_DIR = DATA / "eval" / "openalex-scorer-eval-ucl-handoff-v0.1"
EVAL_FLAT = EVAL_DIR / "openalex-scorer-eval-v0.1.flat.csv.gz"
VENUE_TYPES = DATA / "openalex-scorer-eval-v0.1-venue-types.csv"
EVAL_SCORES = OUT / "eval-scores-0.2.7.csv.gz"

# Where each input comes from, and how to unpack it into DATA. Used for the message when an input is missing.
_SOURCES = {
    TRIAL: (
        "destiny-repository-deduper-trial.zip",
        "unzip -q destiny-repository-deduper-trial.zip -d trial",
    ),
    EVAL_DIR: (
        "openalex-scorer-eval-ucl-handoff-v0.1.clean.tar.gz",
        "mkdir -p eval && tar -xzf openalex-scorer-eval-ucl-handoff-v0.1.clean.tar.gz -C eval --exclude='._*'",
    ),
    VENUE_TYPES: (
        "the venue-types attachment on #61",
        "curl -sL https://github.com/user-attachments/files/32715531/openalex-scorer-eval-v0.1-venue-types.csv.gz"
        " | gunzip > openalex-scorer-eval-v0.1-venue-types.csv",
    ),
}
_DEFAULT_THRESHOLD = 0.85

csv.field_size_limit(sys.maxsize)


def legacy_threshold() -> float:
    """Return the decision threshold recorded in the trial package, or 0.85 if it cannot be read."""
    try:
        return float(
            json.loads((TRIAL / "deduper-configuration.json").read_text())["threshold"]
        )
    except (OSError, KeyError, ValueError):
        return _DEFAULT_THRESHOLD


def require(*paths: Path) -> None:
    """Exit with the full path of each missing input, where it comes from, and how to unpack it."""
    missing = [p for p in paths if not p.exists()]
    if not missing:
        return
    lines = [
        f"Missing input. Inputs are read from {DATA} (set DESTINY_REPRODUCTION_DATA to change this)."
    ]
    for path in missing:
        lines.append(f"\n  not found: {path}")
        for root, (source, command) in _SOURCES.items():
            if path == root or root in path.parents:
                lines.append(
                    f"  it comes from {source}. Put that in {DATA}, then run there:\n    {command}"
                )
    lines.append(
        "\nreproduction/README.md lists every file with its source and SHA-256 sum."
    )
    sys.exit("\n".join(lines))


def fold(text: str) -> str:
    """Lowercase, fold accents and non-breaking spaces, and squeeze whitespace."""
    text = unicodedata.normalize("NFKD", text.replace("\xa0", " "))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text).strip().lower()


def fold_title(text: str) -> str:
    """Fold a title and drop punctuation, for exact-title comparisons."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w ]", " ", fold(text))).strip()
