"""Tests for the v2 scorer: normalisers, comparison levels, identifier rules, scoring and decisions."""

from datetime import date

import pytest
from destiny_sdk.enhancements import AuthorPosition, Authorship
from destiny_sdk.identifiers import DOIIdentifier, PubMedIdentifier

from destiny_deduper.config import ScorerV2Options, get_settings
from destiny_deduper.data_models import Paper, convert_ref_to_paper
from destiny_deduper.dedupe import Deduper, ScorePairConfig
from destiny_deduper.pair_score_result import (
    SCORER_V2_EARLY_STOP_REASONS,
    EarlyStopReason,
    PairLabel,
    get_library_info,
)
from destiny_deduper.scorer_v2 import Outcome, decide, load_parameters, score_pair
from destiny_deduper.scorer_v2.comparisons import (
    ComparisonSettings,
    compare_authors,
    compare_date,
    compare_issue,
    compare_landing_page,
    compare_pages,
    compare_title,
    compare_venue,
    field_levels,
)
from destiny_deduper.scorer_v2.model import identifier_conflict
from destiny_deduper.scorer_v2.normalise import (
    author_overlap,
    doi_key,
    landing_page_ids,
    number_key,
    numbers_conflict,
    title_numbers,
)

D1_DISTINCT = ScorerV2Options()
D1_DUPLICATE = ScorerV2Options(preprint_version_is_duplicate=True)
D2_DISTINCT = ScorerV2Options(repository_copy_is_duplicate=False)


def authors(*names: str) -> list[Authorship]:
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


def paper(**fields) -> Paper:
    if "doi" in fields and isinstance(fields["doi"], str):
        fields["doi"] = DOIIdentifier(identifier=fields["doi"])
    if "pubmed_id" in fields and isinstance(fields["pubmed_id"], int):
        fields["pubmed_id"] = PubMedIdentifier(identifier=fields["pubmed_id"])
    if "authors" in fields and isinstance(fields["authors"], tuple):
        fields["authors"] = authors(*fields["authors"])
    return Paper(**fields)


# --- normalisers -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Carta de enero 10 de 1843", ("10", "1843")),
        ("Informe; II semestre de 2003", ("2", "2003")),
        ("Mix of civil vices", ()),  # words that only look like Roman numerals
        ("Bulletin ⓶ issue", ()),  # non-ASCII digits are not numbers
    ],
)
def test_title_numbers(title, expected):
    assert title_numbers(title) == expected


@pytest.mark.parametrize(
    ("a", "b", "conflict"),
    [
        ("Carta de enero 10 de 1843", "Carta de enero 4 de 1843", True),
        ("Part II of the report", "Part III of the report", True),
        ("A study, 2020", "A study", False),  # one side has no numbers
        ("Proceedings 2020: paper 12", "Paper 12", False),  # subset: added prefix
        (
            "Dye on ZnO (10-10),(0001), and (000-1)",
            "Dye on ZnO(1010), (0001), and (0001)",
            False,
        ),  # spacing only
        ("Effect of {001}<110> texture", "Effect of {0 0 1}<1 1 0> texture", False),
    ],
)
def test_numbers_conflict(a, b, conflict):
    assert numbers_conflict(a, b) is conflict


@pytest.mark.parametrize(
    ("value", "key"),
    [("No. 2", "2"), ("06", "6"), ("Issue 21", "21"), ("vol. 5", "5"), ("1-2", "1-2")],
)
def test_number_key(value, key):
    assert number_key(value) == key


@pytest.mark.parametrize(
    ("a", "b", "overlap"),
    [
        (["E. P. Kontar", "S. Yu"], ["Eduard P. Kontar", "Sijie Yu"], 1.0),
        (["Gálvez, Manuel"], ["Manuel Galvez"], 1.0),
        (["\xa0Wendy Brodribb"], ["Wendy Brodribb"], 1.0),
        (["宗片 比呂夫"], ["比呂夫 宗片"], 1.0),
        (["Manuel Moral"], ["Manuel Payno"], 0.0),  # a shared first name is not a match
        (["Atsushi Togo"], [], None),
    ],
)
def test_author_overlap(a, b, overlap):
    assert author_overlap(a, b) == overlap


def test_doi_key_ignores_case_url_and_punctuation():
    assert doi_key("https://doi.org/10.1016/S1010-6030%2802%2900062-X") == doi_key(
        "10.1016/s1010-6030(02)00062-x"
    )


def test_landing_page_ids():
    ids = landing_page_ids(
        [
            "http://hdl.handle.net/11285/623052",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC1661186/",
            "https://doi.org/10.1234/ABC",
            "https://orcid.org/0000-0001-8638-5121",
            "http://www.une.edu.au/",
        ]
    )
    assert ids["handle"] == {"11285/623052"}
    assert ids["pmcid"] == {"1661186"}
    assert ids["doi"] == {"10.1234/abc"}
    # the handle prefix stands in for a host; ORCID profiles and homepages name no work
    assert ids["host"] == {"handle:11285", "pmc.ncbi.nlm.nih.gov"}
    assert ids["url"] == {"pmc.ncbi.nlm.nih.gov/articles/pmc1661186"}


# --- comparison levels ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "level"),
    [
        (
            "Deduplication methods for bibliographic records",
            "Deduplication Methods for Bibliographic Records.",
            "exact_long",
        ),
        (
            "A study of deduplication methods",
            "A study of deduplication methods",
            "exact_short",
        ),
        ("Book Reviews", "Book reviews", "exact_short"),
        ("Editor-in-Chief's Foreword", "Editor-in-Chief’s Foreword", "exact_short"),  # noqa: RUF001 - curly apostrophe on purpose
        ("Carta de enero 10 de 1843", "Carta de enero 4 de 1843", "numbers_differ"),
        (
            "Informe de Coyuntura Económica Regional del Huila",
            "Informe de Coyuntura Económica Regional del Cauca",
            "one_word_differs",
        ),
        (
            "Deduplication methods for bibliographic records",
            "Deduplication method for bibliographic records",
            "near",
        ),
        ("A study of deduplication", "Something else entirely", "different"),
    ],
)
def test_compare_title(a, b, level):
    assert compare_title(paper(title=a), paper(title=b)) == level


@pytest.mark.parametrize(
    ("a", "b", "level"),
    [
        (("Ann Smith", "Bo Li"), ("Smith, Ann", "Li, Bo"), "half_or_more"),
        (("Ann Smith", "Bo Li", "Cy Jones"), ("A. Smith",), "half_or_more"),
        (
            ("Ann Smith", "Bo Li", "Cy Jones"),
            ("Ann Smith", "Dee Moss", "Eve Hart"),
            "some",
        ),
        (("Manuel Moral",), ("Manuel Payno",), "none"),
    ],
)
def test_compare_authors(a, b, level):
    assert compare_authors(paper(authors=a), paper(authors=b)) == level


@pytest.mark.parametrize(
    ("a", "b", "level"),
    [
        (
            {"publication_date": date(2026, 11, 4)},
            {"publication_date": date(2026, 11, 4)},
            "same_day",
        ),
        (
            {"publication_date": date(2026, 11, 4)},
            {"publication_date": date(2026, 10, 31)},
            "within_month",
        ),
        (
            {"publication_date": date(1982, 5, 1)},
            {"publication_date": date(1982, 3, 1)},
            "different_dates",
        ),
        # 1 January stands in for a year-only date, so it is compared by year
        (
            {"publication_date": date(2010, 1, 1)},
            {"publication_date": date(2010, 1, 1)},
            "year_equal",
        ),
        (
            {"publication_date": date(2010, 1, 1)},
            {"publication_date": date(2010, 7, 3)},
            "year_equal",
        ),
        ({"year": 1987}, {"year": 1986}, "year_close"),
        ({"year": 1987}, {"year": 1982}, "year_far"),
    ],
)
def test_compare_date(a, b, level):
    assert compare_date(paper(title="x", **a), paper(title="x", **b)) == level


@pytest.mark.parametrize(
    ("a", "b", "level"),
    [
        (("Asian Affairs", "journal"), ("Asian Affairs", "journal"), "same_venue"),
        (("Repo A", "repository"), ("Repo A", "repository"), "same_repository"),
        (("Repo A", "repository"), ("Nature", "journal"), "repository_vs_other"),
        (("Repo A", "repository"), ("Zenodo", "repository"), "different_repositories"),
        (("Nature", "journal"), ("Science", "journal"), "different_venues"),
        (("Nature", None), ("Nature", None), "same_name_type_unknown"),
    ],
)
def test_compare_venue(a, b, level):
    pa = paper(journal=a[0], venue_type=a[1])
    pb = paper(journal=b[0], venue_type=b[1])
    assert compare_venue(pa, pb) == level


def test_compare_numbers_and_pages():
    assert compare_issue(paper(issue="No. 2"), paper(issue="2")) == "equal"
    assert compare_issue(paper(issue="11"), paper(issue="10")) == "differ"
    assert compare_pages(paper(pages="1-10"), paper(pages="1-10")) == "equal"
    assert (
        compare_pages(paper(pages="331-349"), paper(pages="331-332"))
        == "same_first_page"
    )
    assert compare_pages(paper(pages="1-2"), paper(pages="5-6")) == "differ"


@pytest.mark.parametrize(
    ("a", "b", "level"),
    [
        (
            ["http://hdl.handle.net/11285/1"],
            ["https://hdl.handle.net/11285/1"],
            "shared",
        ),
        (
            ["http://hdl.handle.net/11285/1"],
            ["http://hdl.handle.net/11285/2"],
            "same_host_different_item",
        ),
        (["http://hdl.handle.net/11285/1"], ["http://hdl.handle.net/10059/1"], None),
        (
            ["https://repo.example.org/item/1"],
            ["https://other.example.org/item/1"],
            None,
        ),
        (
            ["http://www.une.edu.au/"],
            ["http://www.une.edu.au/"],
            None,
        ),  # a homepage is no evidence
    ],
)
def test_compare_landing_page(a, b, level):
    assert compare_landing_page(paper(landing_pages=a), paper(landing_pages=b)) == level


# --- identifier rules and policy switches ----------------------------------------------------------


def test_v2_reasons_are_the_rule_reasons():
    assert {
        EarlyStopReason.DOI_CONFLICT,
        EarlyStopReason.PMID_CONFLICT,
        EarlyStopReason.PMCID_CONFLICT,
        EarlyStopReason.PREPRINT_VERSION,
        EarlyStopReason.REPOSITORY_COPY,
    } == SCORER_V2_EARLY_STOP_REASONS


def test_different_dois_conflict_under_d1():
    a = paper(title="t", doi="10.31234/osf.io/abcde")
    b = paper(title="t", doi="10.1037/abc0000123")
    assert identifier_conflict(a, b, D1_DISTINCT) is EarlyStopReason.DOI_CONFLICT
    # a preprint and its published version: different prefixes, left to the model when D1 is reversed
    assert identifier_conflict(a, b, D1_DUPLICATE) is None


def test_same_prefix_dois_conflict_even_when_versions_are_duplicates():
    a = paper(title="t", doi="10.1080/17501911.2026.2752730")
    b = paper(title="t", doi="10.1080/17501911.2026.2752714")
    assert identifier_conflict(a, b, D1_DUPLICATE) is EarlyStopReason.DOI_CONFLICT


def test_doi_version_suffix_is_not_a_conflict_when_versions_are_duplicates():
    a = paper(title="t", doi="10.1002/14651858.CD001234.pub2")
    b = paper(title="t", doi="10.1002/14651858.CD001234.pub3")
    assert identifier_conflict(a, b, D1_DUPLICATE) is None
    assert identifier_conflict(a, b, D1_DISTINCT) is EarlyStopReason.DOI_CONFLICT


def test_pmid_and_pmcid_conflicts():
    assert (
        identifier_conflict(
            paper(title="t", pubmed_id=1), paper(title="t", pubmed_id=2), D1_DISTINCT
        )
        is EarlyStopReason.PMID_CONFLICT
    )
    a = paper(
        title="t", landing_pages=["https://pmc.ncbi.nlm.nih.gov/articles/PMC1661186/"]
    )
    b = paper(
        title="t", landing_pages=["https://pmc.ncbi.nlm.nih.gov/articles/PMC1661160/"]
    )
    assert identifier_conflict(a, b, D1_DISTINCT) is EarlyStopReason.PMCID_CONFLICT


def test_preprint_version_follows_d1():
    a = paper(title="t", work_type="preprint")
    b = paper(title="t", work_type="article")
    assert identifier_conflict(a, b, D1_DISTINCT) is EarlyStopReason.PREPRINT_VERSION
    assert identifier_conflict(a, b, D1_DUPLICATE) is None
    assert (
        identifier_conflict(a, paper(title="t"), D1_DISTINCT) is None
    )  # unknown type: no rule


def test_repository_copy_follows_d2():
    copy = paper(title="t", journal="Repo", venue_type="repository")
    published = paper(
        title="t", journal="Nature", venue_type="journal", doi="10.1038/x"
    )
    assert identifier_conflict(copy, published, D1_DISTINCT) is None
    assert (
        identifier_conflict(copy, published, D2_DISTINCT)
        is EarlyStopReason.REPOSITORY_COPY
    )
    with_doi = paper(
        title="t", journal="Zenodo", venue_type="repository", doi="10.5281/zenodo.1"
    )
    # a repository copy with its own DOI is not covered by D2; under D1 the different DOIs decide
    assert (
        identifier_conflict(with_doi, published, D2_DISTINCT)
        is EarlyStopReason.DOI_CONFLICT
    )


# --- scoring -------------------------------------------------------------------------------------

LETTER = {
    "authors": ("Víctor Ferrero",),
    "year": 1843,
    "journal": "Repositorio del Tecnológico de Monterrey",
    "venue_type": "repository",
}


def test_series_letters_are_not_duplicates():
    a = paper(title="Carta de junio 2 de 1843 de Víctor Ferrero", **LETTER)
    b = paper(title="Carta de junio 24 de 1843 de Víctor Ferrero", **LETTER)
    result = score_pair(a, b)
    assert result.label is PairLabel.NOT_DUPLICATE
    assert result.field_results["title"].level == "numbers_differ"
    assert result.probability < 0.01


def test_sibling_items_on_one_repository_are_not_duplicates():
    a = paper(
        title="Señor Gobernador Don Mariano Riva Palacio",
        landing_pages=["http://hdl.handle.net/11285/1"],
        **LETTER,
    )
    b = paper(
        title="Señor Gobernador Don Mariano Riva Palacio",
        landing_pages=["http://hdl.handle.net/11285/2"],
        **LETTER,
    )
    assert score_pair(a, b).label is PairLabel.NOT_DUPLICATE


def test_issue_62_examples_with_conflicting_identifiers_stop_early():
    response = paper(
        title="Response to letter to the editor",
        doi="10.1080/17501911.2026.2752730",
        pubmed_id=42979985,
    )
    letter = paper(
        title="Letter to the editor",
        doi="10.1080/17501911.2026.2752714",
        pubmed_id=42965577,
    )
    assert (
        score_pair(response, letter).early_stop_reason is EarlyStopReason.DOI_CONFLICT
    )
    pullorum_a = paper(
        title="Studies in Pullorum Disease",
        landing_pages=["https://pmc.ncbi.nlm.nih.gov/articles/PMC1661186/"],
    )
    pullorum_b = paper(
        title="Studies in Pullorum Disease",
        landing_pages=["https://pmc.ncbi.nlm.nih.gov/articles/PMC1661160/"],
    )
    assert (
        score_pair(pullorum_a, pullorum_b).early_stop_reason
        is EarlyStopReason.PMCID_CONFLICT
    )


def test_repository_record_sharing_a_handle_is_a_duplicate():
    a = paper(
        title="Carta del secretario personal del rey",
        landing_pages=["http://hdl.handle.net/11285/623052"],
        **LETTER,
    )
    b = paper(
        title="Carta del secretario personal del rey",
        landing_pages=["http://hdl.handle.net/11285/623052"],
        **LETTER,
    )
    result = score_pair(a, b)
    assert result.label is PairLabel.DUPLICATE
    assert result.field_results["landing_page"].level == "shared"
    assert result.match_weight is not None


def test_shared_identifier_decides_a_pair():
    a = paper(
        title="Membrane technology for hydrogen",
        doi="10.12968/S0958-2118%2822%2970088-2",
    )
    b = paper(
        title="Membrane technology for hydrogen.", doi="10.12968/s0958-2118(22)70088-2"
    )
    result = score_pair(a, b)
    assert result.field_results["identifier"].level == "shared"
    assert result.probability > 0.999


def test_title_authors_and_year_alone_do_not_merge_two_repository_records():
    # A recurring column and a re-ingested record look the same on these fields alone: send to review.
    a = paper(
        title="Veterinarians of the North-West Territories and Alberta",
        authors=("B.I. Love",),
        year=1983,
        journal="PubMed Central",
        venue_type="repository",
    )
    b = paper(
        title="Veterinarians of the north-west territories and alberta.",
        authors=("Love Bi",),
        year=1983,
        journal="PubMed",
        venue_type="repository",
    )
    result = score_pair(a, b)
    assert result.label is PairLabel.NOT_DUPLICATE
    assert result.probability >= load_parameters().thresholds.review


def test_pair_with_no_comparable_fields_is_unscorable():
    assert score_pair(
        paper(title="t"), paper(year=2020, title=None, isbn=None, journal="J")
    ).label in {
        PairLabel.UNSCORABLE,
        PairLabel.NOT_DUPLICATE,
    }
    assert score_pair(paper(issue="1"), paper(year=2020)).label is PairLabel.UNSCORABLE


def test_parameters_load_and_weights_have_the_expected_signs():
    parameters = load_parameters()
    assert parameters.weight("title", "numbers_differ") < 0
    assert parameters.weight("landing_page", "same_host_different_item") < 0
    assert parameters.weight("landing_page", "shared") > 0
    assert parameters.weight("title", "exact_long") > parameters.weight(
        "title", "exact_short"
    )
    assert parameters.weight("title", "unknown_level") == 0
    assert 0 < parameters.thresholds.review < parameters.thresholds.merge < 1
    assert parameters.digest == load_parameters().digest


# --- decisions per arrival -----------------------------------------------------------------------


def _handle_record(title: str, handle: str) -> Paper:
    return paper(
        title=title, landing_pages=[f"http://hdl.handle.net/11285/{handle}"], **LETTER
    )


def test_decide_duplicate_review_and_distinct():
    arrival = _handle_record("Carta del secretario personal del rey", "623052")
    same = _handle_record("Carta del secretario personal del rey", "623052")
    sibling = _handle_record("Carta del secretario personal del rey", "999999")
    unrelated = _handle_record("Biografía de Gene Kelly", "623860")

    duplicate = decide(arrival, [unrelated, same])
    assert duplicate.outcome is Outcome.DUPLICATE
    assert duplicate.duplicate_of == 1

    assert decide(arrival, [unrelated, sibling]).outcome is Outcome.DISTINCT
    assert decide(arrival, []).outcome is Outcome.DISTINCT


def test_decide_sends_several_close_candidates_to_review():
    arrival = paper(
        title="Veterinarians of the North-West Territories and Alberta",
        authors=("B.I. Love",),
        year=1983,
        journal="PubMed Central",
        venue_type="repository",
    )
    copies = [
        paper(
            title="Veterinarians of the North-West Territories and Alberta",
            authors=("B.I. Love",),
            year=1983,
            journal=f"Repo {i}",
            venue_type="repository",
        )
        for i in range(2)
    ]
    decision = decide(arrival, copies)
    assert decision.outcome is Outcome.REVIEW
    assert decision.reason == "several_candidates"


# --- integration with Deduper, settings and conversion ---------------------------------------------


def test_deduper_dispatches_to_the_chosen_scorer():
    a = _handle_record("Carta del secretario personal del rey", "623052")
    b = _handle_record("Carta del secretario personal del rey", "623052")
    deduper = Deduper(reference=a, candidates=[b])
    legacy = deduper.score_pair(a, b)
    v2 = deduper.score_pair(a, b, config=ScorePairConfig(scorer="fs_v1"))
    assert legacy.match_weight is None
    assert v2.match_weight is not None
    assert v2 == score_pair(a, b)
    assert deduper.decide().outcome is Outcome.DUPLICATE


def test_scorer_setting_switches_the_default(monkeypatch):
    a = _handle_record("Carta del secretario personal del rey", "623052")
    monkeypatch.setattr(get_settings(), "scorer", "fs_v1")
    assert (
        Deduper(reference=a, candidates=[a]).score_pair(a, a).match_weight is not None
    )


def test_library_info_is_unchanged_for_the_legacy_scorer(monkeypatch):
    legacy = get_library_info.__wrapped__()
    assert "scorer" not in legacy.scoring_config
    monkeypatch.setattr(get_settings(), "scorer", "fs_v1")
    v2 = get_library_info.__wrapped__()
    assert v2.scoring_config["parameters_digest"] == load_parameters().digest
    assert v2.decision_threshold == load_parameters().thresholds.merge
    assert v2.config_hash != legacy.config_hash


def test_convert_ref_to_paper_fills_the_v2_fields(valid_complete_destiny_reference):
    converted = convert_ref_to_paper(valid_complete_destiny_reference)
    assert converted.landing_pages == ["https://ucl.ac.uk/"]


@pytest.mark.parametrize(
    ("issn", "kept"),
    [("0953-4563", "0953-4563"), ("1998-409x", "1998-409X"), ("not-an-issn", None)],
)
def test_issn_validator_runs(issn, kept):
    assert Paper(title="t", issn=issn).issn == kept


def test_comparison_settings_live_in_the_parameters():
    assert load_parameters().comparison == ComparisonSettings()


def test_comparison_settings_change_the_levels():
    a, b = paper(title="x", year=1987), paper(title="x", year=1986)
    assert compare_date(a, b) == "year_close"
    assert compare_date(a, b, ComparisonSettings(close_years=0)) == "year_far"
    levels = field_levels(a, b, ComparisonSettings(close_years=0))
    assert levels["date"] == "year_far"
    assert levels["pages"] is None
