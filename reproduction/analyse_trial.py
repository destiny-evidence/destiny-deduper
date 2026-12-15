# Inline script metadata (PEP 723): `uv run <script>` reads this block and runs the script in its own
# environment with these dependencies, independent of this repository's code.
# /// script
# requires-python = ">=3.12"
# dependencies = ["loguru>=0.7", "pandas>=2.2"]
# ///
"""
Reproduce the trial figures in docs/plans/scorer-v2-model.md and docs/plans/issue-62-false-merges.md.

Reads the destiny-repository trial package from data/trial/. It uses evidence the scorer did not see (landing pages,
OpenAlex creation dates, publication dates, volumes) to describe the proposed merges. None of it is a label.

    uv run reproduction/analyse_trial.py
"""

from __future__ import annotations

import re

import pandas as pd
from _common import OUT, TRIAL, fold, legacy_threshold, require
from loguru import logger

THRESHOLD = legacy_threshold()

pd.set_option("display.width", 200)

NUM_RE = re.compile(r"\d+")
HANDLE_RE = r"hdl\.handle\.net/(\d+/[\w.\-]+)"
PMCID_RE = r"PMC(\d+)"
DAY_BINS = [-1, 0, 30, 365, 100_000]
DAY_LABELS = ["0", "1-30", "31-365", ">365"]
TEXT_COLUMNS = [
    "landing_pages_incoming",
    "landing_pages_candidate",
    "pmid_incoming",
    "pmid_candidate",
    "volume_incoming",
    "volume_candidate",
]


def numbers(title: str) -> list[str]:
    """Numbers in a title, without leading zeros."""
    return [str(int(x)) for x in NUM_RE.findall(fold(title))]


def surnames(authors: str) -> set[str]:
    """Crude surname set: the last token of 'First Last', or the part before ',' in 'Last, First'."""
    out = set()
    for raw in fold(authors).split(" | "):
        name = raw.strip()
        if not name:
            continue
        if "," in name:
            out.add(name.split(",")[0].strip())
        elif toks := re.sub(r"[^\w\s-]", " ", name).split():
            out.add(toks[-1])
    return out


def words(title: str) -> set[str]:
    """Word set of a folded title."""
    return set(re.sub(r"[^\w\s]", " ", fold(title)).split())


def doi_base(doi: str) -> str:
    """Drop version suffixes from a DOI."""
    return re.sub(r"(\.pub\d+|\.v\d+|/v\d+)$", "", doi)


def bucket(r: pd.Series) -> str:  # noqa: PLR0911
    """Failure-mode bucket of a proposed merge; the first rule that matches wins."""
    title_in, title_cand = str(r.title_incoming), str(r.title_candidate)
    if numbers(title_in) != numbers(title_cand):
        return "title_numbers_differ"
    if (
        isinstance(r.doi_incoming, str)
        and isinstance(r.doi_candidate, str)
        and r.doi_score == 0
        and doi_base(r.doi_incoming.lower()) != doi_base(r.doi_candidate.lower())
    ):
        return "dois_differ"
    if r.year_score == 0:
        return "years_differ"
    if pd.notna(r.issue_score) and r.issue_score < 1:
        return "issue_differs"
    s_in, s_cand = surnames(str(r.authors_incoming)), surnames(str(r.authors_candidate))
    if s_in and s_cand and not (s_in & s_cand):
        return "no_shared_surname"
    if fold(title_in) != fold(title_cand) and words(title_in) != words(title_cand):
        return "title_words_differ"
    return "agree_on_scored_fields"


def id_relation(a: str, b: str, pattern: str) -> str:
    """Whether two landing-page lists share an identifier of the given kind."""
    ids_a = {m.lower() for m in re.findall(pattern, a, flags=re.IGNORECASE)}
    ids_b = {m.lower() for m in re.findall(pattern, b, flags=re.IGNORECASE)}
    if not ids_a or not ids_b:
        return "missing"
    return "shared" if ids_a & ids_b else "differ"


def value_relation(a: str, b: str) -> str:
    """Whether two plain values are equal."""
    if not a or not b:
        return "missing"
    return "shared" if a == b else "differ"


def section(title: str) -> None:
    """Print a section heading."""
    print(f"\n## {title}\n")


def main() -> None:
    """Print the trial tables."""
    require(
        TRIAL / "proposed-merges.csv", TRIAL / "records.csv", TRIAL / "scored-pairs.csv"
    )
    pm = pd.read_csv(
        TRIAL / "proposed-merges.csv",
        low_memory=False,
        dtype=dict.fromkeys(TEXT_COLUMNS, str),
    )
    pm["bucket"] = pm.apply(bucket, axis=1)

    section("Failure-mode buckets, all 5,799 proposed merges")
    print(pm.bucket.value_counts().to_string())

    read = pm[pm.both_records_read].copy()
    read[TEXT_COLUMNS] = read[TEXT_COLUMNS].fillna("")
    read["conflict"] = read.bucket != "agree_on_scored_fields"
    read["days_apart"] = pd.cut(
        read.openalex_created_days_apart, bins=DAY_BINS, labels=DAY_LABELS
    )

    section(f"Proposed merges with both records read back: {len(read):,}")
    print("days between OpenAlex creation dates, by conflict on a scored field:")
    print(pd.crosstab(read.conflict, read.days_apart, margins=True).to_string())
    print("\ndays apart, by landing-page relation:")
    print(pd.crosstab(read.landing_page, read.days_apart, margins=True).to_string())

    section("Identifier evidence the scorer never saw")
    rel = {
        "handle in landing page": [
            id_relation(a, b, HANDLE_RE)
            for a, b in zip(
                read.landing_pages_incoming, read.landing_pages_candidate, strict=True
            )
        ],
        "PMCID in landing page": [
            id_relation(a, b, PMCID_RE)
            for a, b in zip(
                read.landing_pages_incoming, read.landing_pages_candidate, strict=True
            )
        ],
        "PMID": [
            value_relation(a, b)
            for a, b in zip(read.pmid_incoming, read.pmid_candidate, strict=True)
        ],
        "volume": [
            value_relation(a, b)
            for a, b in zip(read.volume_incoming, read.volume_candidate, strict=True)
        ],
    }
    table = (
        pd.DataFrame({k: pd.Series(v).value_counts() for k, v in rel.items()})
        .T.fillna(0)
        .astype(int)
    )
    table.loc["full publication date"] = pd.Series(
        {
            "shared": (read.publication_date == "same").sum(),
            "differ": (read.publication_date == "different").sum(),
        }
    )
    table = table.fillna(0).astype(int)
    print(table[["shared", "differ", "missing"]].to_string())

    hard_negative = (
        (pd.Series(rel["PMCID in landing page"], index=read.index) == "differ")
        | (pd.Series(rel["PMID"], index=read.index) == "differ")
        | read.doi_mismatch_adjusted
    )
    same_day_sibling = (read.openalex_created_days_apart == 0) & (
        read.landing_page == "same_site_different_pages"
    )
    negative = hard_negative | same_day_sibling | read.conflict
    print(
        f"\nproposals with any negative evidence (differing DOI, PMID or PMCID; same-day sibling on one site;"
        f" conflict on a scored field): {negative.sum():,} of {len(read):,} ({negative.mean():.0%})"
    )

    section("Arrivals with two or more candidates over the threshold")
    sp = pd.read_csv(
        TRIAL / "scored-pairs.csv",
        usecols=["assessment_set", "decision_id", "probability"],
    )
    multi = sp[sp.assessment_set == "two_or_more_clearing"]
    clearing = multi.groupby("decision_id").probability.apply(
        lambda p: int((p >= THRESHOLD).sum())
    )
    print(f"arrivals: {len(clearing):,}")
    print(
        clearing.value_counts()
        .sort_index()
        .rename("arrivals")
        .rename_axis("candidates clearing")
        .to_string()
    )

    section("Most common venues among records read back")
    records = pd.read_csv(
        TRIAL / "records.csv", usecols=["venue"], keep_default_na=False
    )
    print(f"records: {len(records):,}")
    print(records.venue.replace("", "(none)").value_counts().head(5).to_string())

    OUT.mkdir(exist_ok=True)
    pm.to_csv(OUT / "proposed-merges-annotated.csv.gz", index=False)
    logger.info(f"wrote {OUT / 'proposed-merges-annotated.csv.gz'}")


if __name__ == "__main__":
    main()
