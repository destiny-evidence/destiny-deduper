"""Shared paths and text helpers for the reproduction scripts."""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "out"

TRIAL = DATA / "trial"
EVAL_FLAT = (
    DATA
    / "eval"
    / "openalex-scorer-eval-ucl-handoff-v0.1"
    / "openalex-scorer-eval-v0.1.flat.csv.gz"
)
VENUE_TYPES = DATA / "openalex-scorer-eval-v0.1-venue-types.csv"
EVAL_SCORES = OUT / "eval-scores-0.2.7.csv.gz"

THRESHOLD = 0.85

csv.field_size_limit(sys.maxsize)


def require(*paths: Path) -> None:
    """Exit with a pointer to the README if an input file is missing."""
    missing = [p for p in paths if not p.exists()]
    if missing:
        names = ", ".join(str(p.relative_to(HERE)) for p in missing)
        sys.exit(
            f"missing input: {names}. See reproduction/README.md for how to get the data."
        )


def fold(text: str) -> str:
    """Lowercase, fold accents and non-breaking spaces, and squeeze whitespace."""
    text = unicodedata.normalize("NFKD", text.replace("\xa0", " "))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text).strip().lower()


def fold_title(text: str) -> str:
    """Fold a title and drop punctuation, for exact-title comparisons."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w ]", " ", fold(text))).strip()
