# Inline script metadata (PEP 723): `uv run <script>` reads this block and runs the script in its own
# environment with these dependencies, independent of this repository's code.
# /// script
# requires-python = ">=3.12"
# dependencies = ["loguru>=0.7", "pandas>=2.2", "rapidfuzz>=3.14"]
# ///
"""
Reproduce the openalex-scorer-eval v0.1 figures in docs/plans/scorer-v2-model.md.

Reads the eval set and the 0.2.7 scores written by score_eval_set.py, which must run first.

    uv run reproduction/analyse_eval_set.py
"""

from __future__ import annotations

import json
import re

import pandas as pd
from _common import EVAL_FLAT, EVAL_SCORES, fold, fold_title, legacy_threshold, require
from rapidfuzz.distance import JaroWinkler

THRESHOLD = legacy_threshold()

pd.set_option("display.width", 200)

CJK_RE = r"[぀-ヿ一-鿿]"
STRONG = 0.9


def joined(authors: str) -> str:
    """Join authors the way 0.2.7 does."""
    return ", ".join(json.loads(authors)) if authors else ""


def name_keys(authors: str) -> list[tuple[str, set[str]]]:
    """Per author: a surname key, and every name token of two or more characters."""
    keys = []
    for raw in json.loads(authors) if authors else []:
        name = fold(raw)
        if "," in name:
            last = name.split(",")[0]
        else:
            toks = re.findall(r"\w+", name)
            last = toks[-1] if toks else ""
        keys.append((re.sub(r"\W", "", last), set(re.findall(r"\w{2,}", name))))
    return keys


def surname_overlap(a: str, b: str) -> float | None:
    """Share of the shorter author list whose surname appears among the other list's name tokens."""
    keys_a, keys_b = name_keys(a), name_keys(b)
    if not keys_a or not keys_b:
        return None

    def found(key: tuple[str, set[str]], others: list[tuple[str, set[str]]]) -> bool:
        """Whether an author's surname appears among the other list's name tokens."""
        return any(key[0] and key[0] in o[1] for o in others) or any(
            o[0] and o[0] in key[1] for o in others
        )

    hits = max(
        sum(found(k, keys_b) for k in keys_a), sum(found(k, keys_a) for k in keys_b)
    )
    return hits / min(len(keys_a), len(keys_b))


def section(title: str) -> None:
    """Print a section heading."""
    print(f"\n## {title}\n")


def main() -> None:
    """Print the eval-set tables."""
    require(EVAL_FLAT, EVAL_SCORES)
    ev = pd.read_csv(EVAL_FLAT, dtype=str, keep_default_na=False)
    scores = pd.read_csv(
        EVAL_SCORES, dtype={"base_early_stop": str}, keep_default_na=False
    )
    ev = ev.merge(scores, on="pair_id", validate="one_to_one")
    ev["positive"] = ev.relationship_label == "same_publication"
    ev["approved"] = ev.base_probability >= THRESHOLD
    ev["title_exact"] = [
        fold_title(a) == fold_title(b)
        for a, b in zip(ev.incoming_title, ev.held_title, strict=True)
    ]
    ev["authors_jw"] = [
        JaroWinkler.similarity(joined(a), joined(b))
        for a, b in zip(ev.incoming_authors, ev.held_authors, strict=True)
    ]
    ev["venue_jw"] = [
        JaroWinkler.similarity(a, b) if a and b else float("nan")
        for a, b in zip(ev.incoming_journal, ev.held_journal, strict=True)
    ]
    ev["surname_overlap"] = [
        surname_overlap(a, b)
        for a, b in zip(ev.incoming_authors, ev.held_authors, strict=True)
    ]
    ev["irdb"] = ev.incoming_journal.str.contains("IRDB", regex=False)
    ev["cjk"] = ev.incoming_authors.str.contains(CJK_RE) | ev.held_authors.str.contains(
        CJK_RE
    )
    ev["venue_pair"] = (
        ev.incoming_venue_type.replace("", "(none)")
        + "/"
        + ev.held_venue_type.replace("", "(none)")
    )

    pos, neg = ev[ev.positive], ev[~ev.positive]
    section(
        f"Pairs: {len(ev):,} ({len(pos):,} same_publication, {len(neg):,} different_publication)"
    )
    print(
        f"0.2.7 recall at {THRESHOLD}: {pos.approved.mean():.1%} ({pos.approved.sum():,})"
    )
    print(f"0.2.7 false merges: {neg.approved.sum():,}")
    print(f"incoming records with a DOI: {(ev.incoming_doi != '').sum():,}")

    section("Positives: where 0.2.7 loses them")
    print(f"title exact after folding: {pos.title_exact.mean():.1%}")
    print(
        f"author string Jaro-Winkler >= {STRONG}: {(pos.authors_jw >= STRONG).mean():.1%}"
    )
    print(f"venue Jaro-Winkler >= {STRONG}: {(pos.venue_jw >= STRONG).mean():.1%}")
    print(f"year differs: {(pos.incoming_year != pos.held_year).mean():.1%}")
    every = (pos.authors_jw < STRONG) & (pos.surname_overlap >= 1)
    print(
        f"author string Jaro-Winkler < {STRONG} but every surname shared: {every.sum():,}"
    )
    print("\nby venue-type pair (top 6):")
    by_venue = pos.groupby("venue_pair").approved.agg(pairs="size", recall="mean")
    print(
        by_venue.sort_values("pairs", ascending=False)
        .head(6)
        .to_string(float_format="{:.1%}".format)
    )

    section("Negatives")
    print(f"title exact after folding: {neg.title_exact.mean():.1%}")
    print(
        f"median incoming title length (exact-title negatives): {neg[neg.title_exact].incoming_title.str.len().median():.0f}"
    )
    overlap_band = pd.cut(
        ev.surname_overlap.fillna(-1),
        [-2, -0.5, 0, 0.5, 0.999, 9],
        labels=["missing", "0", "(0, 0.5]", "(0.5, 1)", "1"],
    )
    print("\nsurname overlap by label (negatives are author-disjoint by construction):")
    print(pd.crosstab(overlap_band, ev.relationship_label).to_string())

    false_merges = neg[neg.approved]
    print(
        f"\n0.2.7 false merges: {len(false_merges)}; from IRDB: {false_merges.irdb.sum()};"
        f" with CJK names: {false_merges.cjk.sum()}"
    )
    print(
        f"negatives from IRDB with an exact title: {(neg.irdb & neg.title_exact).sum()}"
    )

    section("Preprint-version pairs (preprints are distinct, decided 2026-12-14)")
    one_preprint = (pos.incoming_work_type == "preprint") != (
        pos.held_work_type == "preprint"
    )
    print(f"positives with exactly one side typed preprint: {one_preprint.sum():,}")
    print(
        f"positives pairing a repository record with a journal record: {(pos.venue_pair == 'repository/journal').sum():,}"
    )


if __name__ == "__main__":
    main()
