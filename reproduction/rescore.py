# ruff: noqa: T201
"""Score every pair in the package again with destiny-deduper 0.2.7 and compare with the recorded probability.

Reads only the package's own files: scored-pairs.csv for the values each side was scored on, and records.csv for
the volume and identifiers the evidence does not carry. Early stops carry read-back values instead of compared ones,
so for them the check is that the Deduper stops early again, for the same reason. Builds each Paper as destiny-repository does (venue as
journal, authors in citation order) and calls Deduper(reference=a, candidates=[b]).score_pair(a, b).

    uv run --no-project --with 'destiny-deduper==0.2.7' python rescore.py <package folder>
"""

import csv
import sys
from collections import Counter
from pathlib import Path

from destiny_deduper.data_models import Paper
from destiny_deduper.dedupe import Deduper
from destiny_deduper.logger import logger
from destiny_sdk.enhancements import AuthorPosition, Authorship
from destiny_sdk.identifiers import DOIIdentifier, OpenAlexIdentifier, PubMedIdentifier

logger.disable("destiny_deduper")
csv.field_size_limit(sys.maxsize)


def authors(text: str) -> list[Authorship] | None:
    names = [n for n in text.split(" | ") if n] if text else []
    if not names:
        return None
    last = len(names) - 1
    return [Authorship(display_name=n, position=AuthorPosition.FIRST if i == 0 else
                       AuthorPosition.LAST if i == last else AuthorPosition.MIDDLE) for i, n in enumerate(names)]


def paper(row: dict, side: str, record: dict | None) -> Paper | None:
    record = record or {}
    fields = {
        "doi": DOIIdentifier(identifier=row[f"doi_{side}"]) if row[f"doi_{side}"] else None,
        "title": row[f"title_{side}"] or None,
        "authors": authors(row[f"authors_{side}"]),
        "year": int(row[f"year_{side}"]) if row[f"year_{side}"] else None,
        "journal": row[f"journal_{side}"] or None,
        "pages": row[f"pages_{side}"] or None,
        "issue": row[f"issue_{side}"] or None,
        "volume": record.get("volume") or None,
        "openalex_id": OpenAlexIdentifier(identifier=record["openalex_id"]) if record.get("openalex_id") else None,
        "pubmed_id": PubMedIdentifier(identifier=int(record["pmid"])) if record.get("pmid") else None,
    }
    present = {k: v for k, v in fields.items() if v is not None}
    # A side whose only values are ones the evidence does not carry (ISSN, publisher) cannot be rebuilt here.
    return Paper(**present) if present else None


def main(package: Path) -> None:
    with (package / "records.csv").open(newline="") as fh:
        records = {r["reference_id"]: r for r in csv.DictReader(fh)}
    tally: Counter = Counter()
    worst: dict[str, float] = {}
    with (package / "scored-pairs.csv").open(newline="") as fh:
        for row in csv.DictReader(fh):
            if not row["probability"]:
                tally["unscorable, skipped"] += 1
                continue
            a = paper(row, "incoming", records.get(row["incoming_reference_id"]))
            b = paper(row, "candidate", records.get(row["candidate_reference_id"]))
            if a is None or b is None:
                tally["a side has no value the package carries, skipped"] += 1
                continue
            result = Deduper(reference=a, candidates=[b]).score_pair(a, b)
            if row["values_from"] == "read_back":
                same = result.probability == 0 and (result.early_stop_reason or "") == row["early_stop_reason"]
                tally[("early stop, read-back values", "same stop" if same else "differs")] += 1
                continue
            got = result.probability
            gap = abs(got - float(row["probability"]))
            kind = "proposed merge" if row["is_proposed_merge"] == "True" else "other candidate"
            ok = gap < 1e-6
            tally[(kind, "reproduced" if ok else "differs")] += 1
            worst[kind] = max(worst.get(kind, 0.0), gap)
    for key, n in sorted(tally.items(), key=str):
        print(key, n)
    print("largest gap", worst)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
