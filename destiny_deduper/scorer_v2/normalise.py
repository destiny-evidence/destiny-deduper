"""Normalisation helpers for the v2 scorer: titles, authors, identifiers and landing pages."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from urllib.parse import unquote, urlsplit

from destiny_deduper.normalisers import normalise_doi

_MARKUP_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^\w\s]")
_DIGITS_RE = re.compile(r"[0-9]+")
# Standalone Roman numerals of two or more letters (ii, iv, xii, ...). Single letters are too ambiguous.
_ROMAN_RE = re.compile(r"^(?=[ivxlc]{2,}$)c{0,3}(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$")
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
_HANDLE_RE = re.compile(
    r"(?:hdl\.handle\.net/|/handle/)(\d+(?:\.\d+)*/[\w.\-]+)", re.IGNORECASE
)
_PMCID_RE = re.compile(r"\bPMC(\d+)", re.IGNORECASE)
_DOI_URL_RE = re.compile(r"(?:dx\.)?doi\.org/(10\.\S+)", re.IGNORECASE)
_TOKEN_RE = re.compile(r"\w+")
_NAME_TOKEN_RE = re.compile(r"\w{2,}")
# Title normalisation is cached because each arriving title is compared with every one of its candidates, and a
# candidate's title recurs across arrivals. On the six trial nights (93,584 candidate pairs) the cache made field
# comparison about 40% faster, and held 34,477 distinct titles. 2**16 entries leaves room for a larger batch while
# bounding memory: at a few hundred bytes per entry, the worst case is a few tens of MB.
TITLE_CACHE_SIZE = 2**16


def fold(text: str) -> str:
    """Lowercase, strip markup, fold accents, NBSP and unicode hyphens, and squeeze whitespace."""
    text = _MARKUP_RE.sub(" ", text)
    text = unicodedata.normalize("NFKD", text.replace("\xa0", " "))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return _SPACE_RE.sub(" ", text).strip().lower()


@lru_cache(maxsize=TITLE_CACHE_SIZE)
def title_key(title: str) -> str:
    """Fold a title and drop punctuation, for exact comparisons."""
    return _SPACE_RE.sub(" ", _NON_WORD_RE.sub(" ", fold(title))).strip()


def title_tokens(title: str) -> list[str]:
    """Word tokens of a folded title."""
    return title_key(title).split()


def _roman_value(token: str) -> int:
    """Return the value of a lowercase Roman numeral ("xii" -> 12)."""
    total = 0
    for current, following in zip(token, [*token[1:], ""], strict=True):
        value = _ROMAN_VALUES[current]
        total += -value if following and _ROMAN_VALUES[following] > value else value
    return total


@lru_cache(maxsize=TITLE_CACHE_SIZE)
def title_numbers(title: str) -> tuple[str, ...]:
    """Numbers in a title, in order, as written: digit runs and standalone Roman numerals (as Arabic digits)."""
    numbers: list[str] = []
    for token in title_tokens(title):
        if _ROMAN_RE.match(token):
            numbers.append(str(_roman_value(token)))
        else:
            numbers.extend(_DIGITS_RE.findall(token))
    return tuple(numbers)


def numbers_conflict(title_a: str, title_b: str) -> bool:
    """
    Whether two titles carry conflicting numbers.

    Not a conflict when either title has no numbers, when one title's numbers are a subset of the other's
    (an added subtitle or code), or when the digits only differ in spacing or punctuation ("(10-10)" vs "(1010)").
    """
    nums_a, nums_b = title_numbers(title_a), title_numbers(title_b)
    if not nums_a or not nums_b:
        return False
    set_a, set_b = {int(n) for n in nums_a}, {int(n) for n in nums_b}
    if set_a <= set_b or set_b <= set_a:
        return False
    return "".join(nums_a) != "".join(nums_b)


_NUMBER_LABEL_RE = re.compile(
    r"\b(?:no|nr|num|number|issue|iss|vol|volume|n|suppl|supplement)\b\.?|[#\u00b0\u00ba]"
)


def number_key(value: str) -> str:
    """
    Return a comparable form of a volume or issue, without labels such as "No." or "Vol." or leading zeros.

    "No. 2", "2" and "02" all become "2"; "1-2" stays "1-2"; a value without digits is only folded.
    """
    folded = fold(value)
    digits = _DIGITS_RE.findall(_NUMBER_LABEL_RE.sub(" ", folded))
    if not digits:
        return folded
    return "-".join(str(int(d)) for d in digits)


def author_keys(name: str) -> tuple[str, frozenset[str]]:
    """
    Return a surname key and the set of name tokens for one author.

    The surname is the part before a comma ("Surname, First") or else the last token. All tokens of two or more
    characters are kept, so a key can be found in names written in either order.
    """
    folded = fold(name)
    if "," in folded:
        surname = folded.split(",", 1)[0]
    else:
        tokens = _TOKEN_RE.findall(folded)
        surname = tokens[-1] if tokens else ""
    surname = _NON_WORD_RE.sub("", surname).replace(" ", "")
    return surname, frozenset(_NAME_TOKEN_RE.findall(folded))


def author_overlap(names_a: list[str], names_b: list[str]) -> float | None:
    """
    Share of the shorter author list that is found in the other list, by surname.

    An author is found when their surname is one of the other list's name tokens. Returns None when either list
    is empty.
    """
    keys_a = [author_keys(n) for n in names_a if n and n.strip()]
    keys_b = [author_keys(n) for n in names_b if n and n.strip()]
    if not keys_a or not keys_b:
        return None
    tokens_a = frozenset().union(*(t for _, t in keys_a))
    tokens_b = frozenset().union(*(t for _, t in keys_b))
    hits_a = sum(1 for surname, _ in keys_a if surname and surname in tokens_b)
    hits_b = sum(1 for surname, _ in keys_b if surname and surname in tokens_a)
    return min(1.0, max(hits_a, hits_b) / min(len(keys_a), len(keys_b)))


def doi_key(doi: str | None) -> str | None:
    """Normalised DOI with punctuation variants removed, or None."""
    normalised = normalise_doi(doi) if doi else None
    if not normalised:
        return None
    return re.sub(r"[^\w/.]", "", normalised.lower())


def doi_prefix(doi_key_value: str) -> str:
    """Registrant prefix of a normalised DOI."""
    return doi_key_value.split("/", 1)[0]


def doi_version_base(doi_key_value: str) -> str:
    """DOI without a trailing version suffix (.pubN, .vN, /vN)."""
    return re.sub(r"(\.pub\d+|\.v\d+|/v\d+)$", "", doi_key_value)


# Hosts whose pages describe a person, not a work.
_PERSON_HOSTS = {"orcid.org"}
_HOMEPAGE_PATH_RE = re.compile(r"^(/(index|default|home)\.\w+)?$")


def _url_key(url: str) -> tuple[str, str] | None:
    """
    (host, path) of a URL, ignoring scheme, www., case and a trailing slash; None if the URL names no work.

    A site's homepage ("http://www.une.edu.au/") or a person's profile (orcid.org) says nothing about which work a
    record is, so two records pointing there do not share a page.
    """
    parts = urlsplit(url.strip())
    host = parts.netloc.lower().removeprefix("www.")
    path = unquote(parts.path).rstrip("/").lower()
    if (
        not host
        or host in _PERSON_HOSTS
        or (_HOMEPAGE_PATH_RE.match(path) and not parts.query)
    ):
        return None
    query = f"?{parts.query.lower()}" if parts.query else ""
    return host, path + query


def landing_page_ids(urls: list[str]) -> dict[str, frozenset[str]]:
    """
    Find identifiers in landing-page URLs.

    Returns typed identifiers (`handle`, `pmcid`, `doi`), the normalised URLs (`url`) and the hosts (`host`).
    DOI resolver URLs only contribute their DOI, and handle resolver URLs their handle, with the handle prefix as
    the host: two different DOIs on doi.org are not two pages of one site.
    """
    found: dict[str, set[str]] = {
        "handle": set(),
        "pmcid": set(),
        "doi": set(),
        "url": set(),
        "host": set(),
    }
    for url in urls:
        decoded = unquote(url)
        handles = [m.lower() for m in _HANDLE_RE.findall(decoded)]
        found["handle"].update(handles)
        # A handle's prefix names its repository, so it stands in for the host.
        found["host"].update(f"handle:{h.split('/', 1)[0]}" for h in handles)
        found["pmcid"].update(m for m in _PMCID_RE.findall(decoded))
        doi_match = _DOI_URL_RE.search(decoded)
        if doi_match:
            key = doi_key(doi_match.group(1))
            if key:
                found["doi"].add(key)
            continue
        url_key = _url_key(url)
        if url_key and url_key[0] != "hdl.handle.net":
            found["url"].add(f"{url_key[0]}{url_key[1]}")
            found["host"].add(url_key[0])
    return {k: frozenset(v) for k, v in found.items()}
