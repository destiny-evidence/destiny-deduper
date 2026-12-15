"""
Load the trial and eval pairs as `Paper` pairs for fitting and benchmarking the v2 scorer.

Both datasets are split in two by a stable hash: the eval set by `component_id`, so that pairs from one group of
records never land on both sides, and the trial by arrival (`decision_id`). The `fit` half is used for fitting and
calibration, the `test` half only for the benchmark.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date

from _common import EVAL_FLAT, TRIAL, VENUE_TYPES
from destiny_sdk.enhancements import AuthorPosition, Authorship
from destiny_sdk.identifiers import DOIIdentifier, PubMedIdentifier

from destiny_deduper.data_models import Paper
from destiny_deduper.logger import logger

logger.disable("destiny_deduper")

SPLITS = ("fit", "test")
# Plant-germplasm accession records ("Abrus precatorius CIAT18071"). The eval set labels accessions curated by one
# person as the same publication through their shared ORCID, but each accession is a different record.
ACCESSION_RE = re.compile(r"\b(?:CIAT|NGB|SVGB|INIAP|IRGC|ICG|PI)[- ]?(?:ECU-)?\d{2,}")


def split_of(key: str) -> str:
    """Stable 50/50 split by key."""
    return SPLITS[int(hashlib.sha256(key.encode()).hexdigest(), 16) % 2]


@dataclass(frozen=True)
class Pair:
    """A labelled or unlabelled record pair."""

    pair_id: str
    group: str
    split: str
    a: Paper
    b: Paper
    label: str | None = None
    stratum: str = ""


def _authorships(names: list[str]) -> list[Authorship] | None:
    """Turn author names into Authorships in citation order, or None if there are none."""
    names = [n for n in names if n and n.strip()]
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


def _pmid(value: str) -> PubMedIdentifier | None:
    """Parse a PubMed id, which may be given as a URL, or return None."""
    if not value:
        return None
    digits = value.rstrip("/").rsplit("/", 1)[-1]
    return PubMedIdentifier(identifier=int(digits)) if digits.isdigit() else None


def _date(value: str) -> date | None:
    """Parse an ISO date, or return None if it is empty or malformed."""
    try:
        return date.fromisoformat(value[:10]) if value else None
    except ValueError:
        return None


def _paper(**fields: object) -> Paper | None:
    """Build a Paper from the non-empty fields, or return None if there are none."""
    present = {k: v for k, v in fields.items() if v not in (None, "", [])}
    return Paper(**present) if present else None


def eval_paper(row: dict[str, str], side: str, venue_type: str) -> Paper | None:
    """One side of an eval-set pair."""

    def get(field: str) -> str:
        """Return one field of this side of the row."""
        return row[f"{side}_{field}"]

    return _paper(
        doi=DOIIdentifier(identifier=get("doi")) if get("doi") else None,
        pubmed_id=_pmid(get("pubmed_id")),
        title=get("title"),
        authors=_authorships(json.loads(get("authors")) if get("authors") else []),
        year=int(get("year")) if get("year") else None,
        journal=get("journal"),
        venue_type=venue_type if venue_type and venue_type != "(none)" else None,
        pages=get("pages"),
        volume=get("volume"),
        issue=get("issue"),
        work_type=get("work_type"),
    )


def eval_label(
    row: dict[str, str], *, preprint_version_is_duplicate: bool = False
) -> tuple[str, str]:
    """
    Label and stratum of an eval-set pair under decision D1.

    Positives where exactly one side is typed `preprint` are version pairs: duplicates only if D1 says so.
    Positives between germplasm accession records are relabelled as different works (stratum `accession`).
    """
    if row["relationship_label"] == "different_publication":
        return "different", "negative"
    if ACCESSION_RE.search(row["incoming_title"]) or ACCESSION_RE.search(
        row["held_title"]
    ):
        return "different", "accession"
    one_preprint = (row["incoming_work_type"] == "preprint") != (
        row["held_work_type"] == "preprint"
    )
    if one_preprint:
        return (
            "same" if preprint_version_is_duplicate else "different"
        ), "version_pair"
    return "same", "positive"


def load_eval() -> list[Pair]:
    """All eval-set pairs that can be built."""
    with VENUE_TYPES.open(newline="") as fh:
        venue_types = {r["pair_id"]: r for r in csv.DictReader(fh)}
    pairs = []
    with gzip.open(EVAL_FLAT, "rt", newline="") as fh:
        for row in csv.DictReader(fh):
            vt = venue_types[row["pair_id"]]
            a = eval_paper(row, "incoming", vt["incoming_venue_type"])
            b = eval_paper(row, "held", vt["held_venue_type"])
            if a is None or b is None:
                continue
            label, stratum = eval_label(row)
            if stratum == "negative" and "IRDB" in row["incoming_journal"]:
                stratum = "negative_irdb"  # many of these look mislabelled; reported separately
            pairs.append(
                Pair(
                    row["pair_id"],
                    row["component_id"],
                    split_of(row["component_id"]),
                    a,
                    b,
                    label,
                    stratum,
                )
            )
    return pairs


def trial_paper(record: dict[str, str]) -> Paper | None:
    """Build a trial record as destiny-repository could, with the v2 fields."""
    return _paper(
        doi=DOIIdentifier(identifier=record["doi"]) if record["doi"] else None,
        pubmed_id=_pmid(record["pmid"]),
        title=record["title"],
        authors=_authorships(
            record["authors"].split(" | ") if record["authors"] else []
        ),
        year=int(record["year"]) if record["year"] else None,
        publication_date=_date(record["publication_date"]),
        journal=record["venue"],
        venue_type=record["venue_type"] or None,
        volume=record["volume"],
        issue=record["issue"],
        pages=record["pages"],
        landing_pages=record["landing_pages"].split()
        if record["landing_pages"]
        else None,
    )


@dataclass(frozen=True)
class TrialPair:
    """A trial candidate pair, with what 0.2.7 recorded for it."""

    pair: Pair
    assessment_set: str
    probability_027: float
    proposed_027: bool


def load_trial() -> list[TrialPair]:
    """All trial pairs whose records were read back."""
    with (TRIAL / "records.csv").open(newline="") as fh:
        papers = {r["reference_id"]: trial_paper(r) for r in csv.DictReader(fh)}
    out = []
    with (TRIAL / "scored-pairs.csv").open(newline="") as fh:
        for row in csv.DictReader(fh):
            a = papers.get(row["incoming_reference_id"])
            b = papers.get(row["candidate_reference_id"])
            if a is None or b is None or not row["probability"]:
                continue
            pair = Pair(
                f"{row['incoming_reference_id']}:{row['candidate_reference_id']}",
                row["decision_id"],
                split_of(row["decision_id"]),
                a,
                b,
            )
            out.append(
                TrialPair(
                    pair,
                    row["assessment_set"],
                    float(row["probability"]),
                    row["is_proposed_merge"] == "True",
                )
            )
    return out
