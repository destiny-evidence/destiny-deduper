# Inline script metadata (PEP 723): `uv run <script>` reads this block and runs the script in its own
# environment with these dependencies, independent of this repository's code.
# /// script
# requires-python = ">=3.12"
# dependencies = ["destiny-deduper==0.2.7", "loguru>=0.7"]
# ///
"""
Score openalex-scorer-eval v0.1 with destiny-deduper 0.2.7 and reproduce the #61 counts.

Each pair is scored three ways:

- `base`: as released;
- `both`: `journal` left empty when both venues are repositories;
- `either`: `journal` left empty when either venue is a repository.

Writes out/eval-scores-0.2.7.csv.gz, one row per pair, and prints how many pairs of each label clear 0.85.

    uv run reproduction/score_eval_set.py
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import Counter

from _common import EVAL_FLAT, EVAL_SCORES, OUT, VENUE_TYPES, legacy_threshold, require
from destiny_sdk.enhancements import AuthorPosition, Authorship
from destiny_sdk.identifiers import DOIIdentifier, PubMedIdentifier

from destiny_deduper.data_models import Paper
from destiny_deduper.dedupe import Deduper
from destiny_deduper.logger import logger

THRESHOLD = legacy_threshold()

logger.disable("destiny_deduper")

VARIANTS = ("base", "both", "either")


def authorships(text: str) -> list[Authorship] | None:
    """Turn the JSON author list into Authorships in citation order."""
    names = [n for n in (json.loads(text) if text else []) if n]
    if not names:
        return None
    last = len(names) - 1
    return [
        Authorship(
            display_name=n,
            position=AuthorPosition.FIRST
            if i == 0
            else AuthorPosition.LAST
            if i == last
            else AuthorPosition.MIDDLE,
        )
        for i, n in enumerate(names)
    ]


def paper(row: dict[str, str], side: str, *, drop_journal: bool) -> Paper | None:
    """Build one side of a pair as a Paper, or None if it has no usable value."""

    def get(field: str) -> str | None:
        """Return one field of this side, or None if empty."""
        return row[f"{side}_{field}"] or None

    pmid = get("pubmed_id")
    fields = {
        "doi": DOIIdentifier(identifier=get("doi")) if get("doi") else None,
        "title": get("title"),
        "authors": authorships(row[f"{side}_authors"]),
        "year": int(get("year")) if get("year") else None,
        "journal": None if drop_journal else get("journal"),
        "pages": get("pages"),
        "issue": get("issue"),
        "volume": get("volume"),
        # Some PubMed ids are given as URLs.
        "pubmed_id": PubMedIdentifier(
            identifier=int(pmid.rstrip("/").rsplit("/", 1)[-1])
        )
        if pmid
        else None,
    }
    present = {k: v for k, v in fields.items() if v is not None}
    return Paper(**present) if present else None


def main() -> None:
    """Score every pair and print the #61 counts."""
    require(EVAL_FLAT, VENUE_TYPES)
    with VENUE_TYPES.open(newline="") as fh:
        venue_types = {r["pair_id"]: r for r in csv.DictReader(fh)}
    OUT.mkdir(exist_ok=True)
    approved: Counter = Counter()
    with (
        gzip.open(EVAL_FLAT, "rt", newline="") as fh,
        gzip.open(EVAL_SCORES, "wt", newline="") as out_fh,
    ):
        writer = csv.writer(out_fh)
        writer.writerow(
            ["pair_id", "incoming_venue_type", "held_venue_type"]
            + [f"{v}_{k}" for v in VARIANTS for k in ("probability", "early_stop")]
        )
        for row in csv.DictReader(fh):
            vt = venue_types[row["pair_id"]]
            repo_in = vt["incoming_venue_type"] == "repository"
            repo_held = vt["held_venue_type"] == "repository"
            drop = {
                "base": False,
                "both": repo_in and repo_held,
                "either": repo_in or repo_held,
            }
            values = []
            for variant in VARIANTS:
                a = paper(row, "incoming", drop_journal=drop[variant])
                b = paper(row, "held", drop_journal=drop[variant])
                if a is None or b is None:
                    values += [0.0, "unbuildable"]
                    continue
                result = Deduper(reference=a, candidates=[b]).score_pair(a, b)
                values += [result.probability, result.early_stop_reason or ""]
                if result.probability >= THRESHOLD:
                    approved[variant, row["relationship_label"]] += 1
            writer.writerow(
                [
                    row["pair_id"],
                    vt["incoming_venue_type"],
                    vt["held_venue_type"],
                    *values,
                ]
            )
    print(f"pairs clearing {THRESHOLD}:")
    for variant in VARIANTS:
        print(
            f"  {variant:7}"
            f" same_publication {approved[variant, 'same_publication']:6}"
            f"  different_publication {approved[variant, 'different_publication']:4}"
        )
    logger.info(f"wrote {EVAL_SCORES}")


if __name__ == "__main__":
    main()
