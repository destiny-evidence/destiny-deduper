"""
Field comparisons for the v2 scorer.

Each comparison maps a pair of records to one named level, or to None when either side lacks the field. The
model gives each level its own weight, so agreement, disagreement and absence are distinct outcomes.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from functools import lru_cache
from typing import TYPE_CHECKING

from rapidfuzz.distance import JaroWinkler, Levenshtein

from destiny_deduper.config import get_settings
from destiny_deduper.normalisers import normalise_pages
from destiny_deduper.scorer_v2.normalise import (
    author_overlap,
    fold,
    landing_page_ids,
    number_key,
    numbers_conflict,
    title_key,
    title_tokens,
)

if TYPE_CHECKING:
    from destiny_deduper.data_models import Paper

REPOSITORY = "repository"
# Titles with fewer informative words than this are short: "Editorial", "Book Reviews", "Editor-in-Chief's Foreword".
SHORT_TITLE_TOKENS = 4
_MIN_INFORMATIVE_LENGTH = 3


def informative_token_count(key: str) -> int:
    """Words of three or more characters that are not stopwords."""
    stopwords = _title_stopwords()
    return sum(
        1
        for t in key.split()
        if len(t) >= _MIN_INFORMATIVE_LENGTH and t not in stopwords
    )


@lru_cache(maxsize=1)
def _title_stopwords() -> frozenset[str]:
    return frozenset(get_settings().stopwords.title)


STRONG_TITLE_SIMILARITY = 0.95
SAME_WORD_SIMILARITY = 0.75
WEAK_TITLE_SIMILARITY = 0.85
VENUE_SAME_NAME = 0.92
YEARS_CLOSE = 2
DAYS_CLOSE = 31
AUTHORS_MOST = 0.5

Level = str | None


def author_names(paper: Paper) -> list[str]:
    """Return author display names in citation order."""
    if not paper.authors:
        return []
    return [
        str(getattr(a, "display_name", "") or "")
        for a in paper.authors
        if a is not None
    ]


def compare_title(a: Paper, b: Paper) -> Level:  # noqa: PLR0911
    """
    Title levels.

    exact_long / exact_short: equal after folding, split by how many informative words the title has: short,
    generic titles ("Editor-in-Chief's Foreword", "Book Reviews") are shared by many different works.
    numbers_differ: the titles carry conflicting numbers ("Carta de enero 4" vs "Carta de enero 10").
    one_word_differs: same length, exactly one word replaced by a different word ("Huila" vs "Cauca"), not a
    plural or a typo.
    near / partial / different: by normalised Levenshtein similarity.
    """
    if not a.title or not b.title:
        return None
    key_a, key_b = title_key(a.title), title_key(b.title)
    if not key_a or not key_b:
        return None
    if key_a == key_b:
        return (
            "exact_long"
            if informative_token_count(key_a) >= SHORT_TITLE_TOKENS
            else "exact_short"
        )
    if numbers_conflict(a.title, b.title):
        return "numbers_differ"
    tokens_a, tokens_b = title_tokens(a.title), title_tokens(b.title)
    if len(tokens_a) == len(tokens_b):
        differing = [(x, y) for x, y in zip(tokens_a, tokens_b, strict=True) if x != y]
        # One word replaced by a different word; a plural or a typo is not a different word.
        if (
            len(differing) == 1
            and Levenshtein.normalized_similarity(*differing[0]) < SAME_WORD_SIMILARITY
        ):
            return "one_word_differs"
    similarity = Levenshtein.normalized_similarity(key_a, key_b)
    if similarity >= STRONG_TITLE_SIMILARITY:
        return "near"
    if similarity >= WEAK_TITLE_SIMILARITY:
        return "partial"
    return "different"


def compare_authors(a: Paper, b: Paper) -> Level:
    """
    Compare authors by surname overlap over the shorter list: half_or_more, some, none.

    All and most are one level: repository records often list only the institution's own authors, so a partial
    list is as typical of a duplicate as a full one.
    """
    overlap = author_overlap(author_names(a), author_names(b))
    if overlap is None:
        return None
    if overlap >= AUTHORS_MOST:
        return "half_or_more"
    if overlap > 0:
        return "some"
    return "none"


def _is_placeholder(value: date) -> bool:
    """Whether a date is a 1 January stand-in for a year-only date."""
    return value.month == 1 and value.day == 1


def compare_date(a: Paper, b: Paper) -> Level:
    """
    Date levels.

    When both sides have a precise publication date (not a 1 January stand-in for a year): same_day, within_month
    (31 days or less), or different_dates. Two records of one recurring column, months apart, differ here.
    Otherwise, including two equal 1 January dates, by year: year_equal, year_close (2 years or less) or year_far.
    """
    date_a, date_b = a.publication_date, b.publication_date
    if date_a and date_b:
        if date_a == date_b and not _is_placeholder(date_a):
            return "same_day"
        if not _is_placeholder(date_a) and not _is_placeholder(date_b):
            return (
                "within_month"
                if abs((date_a - date_b).days) <= DAYS_CLOSE
                else "different_dates"
            )
    year_a = a.year or (date_a.year if date_a else None)
    year_b = b.year or (date_b.year if date_b else None)
    if year_a is None or year_b is None:
        return None
    if year_a == year_b:
        return "year_equal"
    if abs(year_a - year_b) <= YEARS_CLOSE:
        return "year_close"
    return "year_far"


def compare_venue(a: Paper, b: Paper) -> Level:
    """
    Venue levels, using the venue type when known (#61).

    A shared repository name is weak evidence; a repository against any other venue is its own level, because a
    repository copy of a journal article names the repository, not the journal.
    """
    if not a.journal or not b.journal:
        return None
    same_name = (
        JaroWinkler.similarity(fold(a.journal), fold(b.journal)) >= VENUE_SAME_NAME
    )
    type_a, type_b = a.venue_type, b.venue_type
    if type_a is None or type_b is None:
        return "same_name_type_unknown" if same_name else "different_type_unknown"
    repo_a, repo_b = type_a == REPOSITORY, type_b == REPOSITORY
    if repo_a and repo_b:
        return "same_repository" if same_name else "different_repositories"
    if repo_a or repo_b:
        return "repository_vs_other"
    return "same_venue" if same_name else "different_venues"


def _compare_number(value_a: str | None, value_b: str | None) -> Level:
    if not value_a or not value_b:
        return None
    key_a, key_b = number_key(value_a), number_key(value_b)
    if not key_a or not key_b:
        return None
    return "equal" if key_a == key_b else "differ"


def compare_volume(a: Paper, b: Paper) -> Level:
    """Volume levels: equal, differ."""
    return _compare_number(a.volume, b.volume)


def compare_issue(a: Paper, b: Paper) -> Level:
    """Issue levels: equal, differ."""
    return _compare_number(a.issue, b.issue)


def compare_pages(a: Paper, b: Paper) -> Level:
    """Page levels: equal, same_first_page, differ."""
    pages_a, pages_b = normalise_pages(a.pages), normalise_pages(b.pages)
    if not pages_a or not pages_b:
        return None
    if pages_a == pages_b:
        return "equal"
    if pages_a.split("-")[0] == pages_b.split("-")[0]:
        return "same_first_page"
    return "differ"


def compare_landing_page(a: Paper, b: Paper) -> Level:
    """
    Landing-page levels.

    shared: a URL, handle, PMCID or DOI appears on both sides.
    same_host_different_item: both sides have pages on one host (or handles under one prefix), but none in
    common. Typical of two different items from one repository.

    Pages on different hosts give no level: that the records come from two sources is already the venue's
    evidence, and counting it twice would overstate it.
    """
    if not a.landing_pages or not b.landing_pages:
        return None
    ids_a, ids_b = landing_page_ids(a.landing_pages), landing_page_ids(b.landing_pages)
    if any(ids_a[k] & ids_b[k] for k in ("url", "handle", "pmcid", "doi")):
        return "shared"
    if ids_a["host"] & ids_b["host"]:
        return "same_host_different_item"
    return None


COMPARISONS: dict[str, Callable[[Paper, Paper], Level]] = {
    "title": compare_title,
    "authors": compare_authors,
    "date": compare_date,
    "venue": compare_venue,
    "volume": compare_volume,
    "issue": compare_issue,
    "pages": compare_pages,
    "landing_page": compare_landing_page,
}


def comparison_vector(a: Paper, b: Paper) -> dict[str, Level]:
    """Compare every field of a pair, returning its levels."""
    return {field: compare(a, b) for field, compare in COMPARISONS.items()}
