# Plan: a re-specified pair scorer (scorer v2) for #61 and #62

## tl, dr

The 0.2.7 scorer merged different works because it scored a disagreeing field the same as a missing one, gave full credit for common values such as a shared repository name, and decided each candidate pair on its own. This plan replaces it with an opt-in scorer that applies identifier rules first, then weighs each field's agreement and disagreement with a fitted Fellegi–Sunter model, and decides per arriving record, sending ambiguous cases to review. On held-out data it finds 32% of known duplicates instead of 20%, makes no false merges among the clean labelled negatives, and drops every sibling-record merge from the trial; what remains before it becomes the default is human adjudication and a biomedical regression check.

Status: implemented (opt-in), 2026-12-14. See "Implementation and results" for what changed from the proposal, and for what remains before v2 becomes the default. Includes findings from the labelled openalex-scorer-eval v0.1 set and decisions D1–D2. Every figure is reproducible with the scripts in `reproduction/`. Supersedes steps 1–6 of `issue-62-false-merges.md`; step 0 (evaluation harness) is kept and still comes first.

## Why patch-by-patch is not enough

The November plan fixed the 0.2.7 scorer one rule at a time. The trial data shows the problems are in how the model is specified, not in individual rules:

1. **Disagreement and missing data are the same thing.** Every field contributes `similarity × weight`, so a different year, issue or DOI scores exactly like an absent one. Evidence against a match can only come from hand-written early-stop rules.
2. **Agreement is worth the same however common the value is.** Sharing the venue "Repositorio del Tecnológico de Monterrey" (10,569 of 42,747 records read back), the author "Corporación Autónoma Regional de Cundinamarca", or the title "Book Reviews" counts as much as sharing a rare journal, a named author or a distinctive title.
3. **Pairs are decided one at a time.** 4,047 arrivals had two or more candidates over 0.85, and 566 had all ten. When ten records match equally well, none of them is a duplicate. They are a series.
4. **The model ignores the evidence that separates series from duplicates.** destiny-repository holds this evidence, but `Paper` cannot carry it: landing pages (with handles and PMCIDs), full publication dates, venue type and OpenAlex creation dates.
5. **The weights were fitted on biomedical database exports.** 90% of the trial proposals are repository/repository pairs.

## What the trial data shows

The figures below come from 5,780 proposed merges where both records were read back, reproduced with `misc/rescore/rescore.py`. That run matches the README exactly: 5,798 of 5,799 proposals and 41,052 of 41,053 other candidates reproduce, and 46,750 of 46,751 early stops stop again for the same reason.

**Two populations account for most of the proposals:**

| | Created in OpenAlex the same day | Created more than a year apart |
| --- | ---: | ---: |
| Proposals | 3,045 | 2,113 |
| ...with a title/author/DOI conflict | 2,918 (96%) | 118 (6%) |
| ...on the same site but a different landing page | 3,026 | 108 |
| What they look like | sibling items from one repository harvest: letters, bulletins, PMC news items with consecutive PMCIDs or handles | the same work re-ingested, a repository migration (e.g. `epubs.scu.edu.au` → `researchportal.scu.edu.au`), or OpenAlex re-minting an ID |

**There is hard identifier evidence that the scorer never saw:**

| Evidence (both sides present) | Shared | Different |
| --- | ---: | ---: |
| Handle in the landing page | 141 | 2,387 |
| PMCID in the landing page | 9 | 86 |
| Volume | 247 | 37 |
| Full publication date | 4,271 | 1,509 |

**3,318 of the 5,780 proposals (57%) carry at least one piece of negative evidence.** That is a differing DOI, PMID or PMCID, a same-day sibling from one site, or a conflict on a scored field. 0.2.7 treated all of these as neutral or near-neutral.

## What openalex-scorer-eval v0.1 shows

The handoff (`openalex-scorer-eval-ucl-handoff-v0.1`) has 150,730 pairs: 140,878 `same_publication` and 9,852 `different_publication`. Its checksums match the manifest. Scored with 0.2.7, it reproduces every #61 figure exactly:

- as released: 25,140 positives and 120 negatives approved;
- no journal credit when both venues are repositories: 23,760 and 97;
- no journal credit when either venue is a repository: 14,373 and 30.

All labels are silver: automatic and unreviewed.

**It measures recall well. 0.2.7 finds only 18% of the positives**, and loses them on authors and venue, not title.

- 89% of positive titles are exact after normalisation, but only 27% have author-string Jaro-Winkler ≥ 0.9, and only 2% have a venue Jaro-Winkler ≥ 0.9.
- **Author formats.** 65,815 positives share every surname but score below 0.9 on the joined string. Typical differences: "E. P. Kontar" vs "Eduard P. Kontar", "Jeffrey, Natasha", or CJK and romanised names mixed in one list.
- **Repository copies of journal articles.** 76,012 positives pair a repository record with a journal record. That is mostly green open access: the same article deposited in an institutional repository. These are duplicates (decision D2), and must score venue disagreement as neutral, which the broader #61 change ("either is a repository") would break.
- **Years.** These differ in 28% of positives, for example deposit year vs publication year, so the year comparison needs a "close" level.
- **No DOIs on the incoming side.** No incoming record has a DOI (strata `doi_less_*`). This set cannot test DOI rules; only the trial can.

**It measures precision weakly, and some of its negative labels are wrong.**

- **Negatives are defined by disjoint author names**, so any author comparison separates them almost perfectly by construction. They cannot be used to judge an author feature.
- **They are still useful for title genericness.** 97% have exact titles, typically short and generic: median 24 characters, such as "Archival Version", "A Priori Knowledge" or "Wireless Internet".
- **Label errors.** 116 of 0.2.7's 120 "false merges" come from IRDB (the Japanese institutional repositories database), and 109 involve CJK names. In these, the repository record lists only the institution's own author, and the journal record lists others. On inspection they look like the same papers. About 540 negatives have this IRDB, exact-title pattern. They need adjudicating, or excluding with the reason recorded.
- **Preprints.** Preprints are distinct (decision D1), so the 6,915 positives where exactly one side has work type `preprint` move out of the positive set. They become a "version pair" stratum: treated as negatives, with a sample adjudicated, because the work-type field is noisy.

## Proposed model

The model has four layers, each separately testable. Layers C and D replace the 0.2.7 logistic regression and the early-stop list. 0.2.7 stays available behind configuration for comparison and rollback.

### Layer A: richer, optional inputs

Add optional fields to `Paper`. A field that is absent gets the "missing" level, which carries no weight, so existing callers keep working.

- `venue_type`: the OpenAlex source type (#61).
- `publication_date`: the full date.
- `landing_pages`: a list of URLs. The normaliser extracts typed identifiers from them: handle, PMCID, DOI, arXiv id, and a `(host, item-id)` key for repository URLs.
- `pmcid`: also taken from landing pages.
- `source_created_date`: OpenAlex's `created_date`. It is optional, and kept only if the evaluation shows it helps outside OpenAlex.

Normalisation is shared across all comparisons:

- fold Unicode, NBSP and hyphens; strip HTML and MathML;
- extract numbers from titles: digit runs, Roman numerals, and month and day names in English and Spanish;
- split authors into surname keys, handling "Surname, First".

Fix the ISSN validator, which is currently dead code, so ISSN can be used.

### Layer B: identifier rules (deterministic)

These are a few auditable rules that run before the model.

**Same work:** the normalised DOI, PMID or PMCID is equal, and no other identifier conflicts.

**Different works:**

- both have DOIs and the DOIs differ. destiny-repository has said a preprint and its published version are distinct, so this applies across prefixes too. The `.pubN`, punctuation and case variants stay as they are;
- the PMIDs differ;
- the PMCIDs differ.

Handles are not a rule. A repository can deposit the same item twice, so a differing handle goes to the model as strong negative evidence instead.

### Layer C: a Fellegi–Sunter comparison model

Each field is compared into a small set of levels. Each level carries a log Bayes factor, `log2(m/u)`:

- `m` is P(level | same work);
- `u` is P(level | different works).

The match weight is the prior log-odds plus the sum over fields.

The specification itself fixes problems 1 and 2:

- **Disagreement** has its own level, with a negative weight.
- **Missing** is a level with weight 0.
- **Common values** earn less, through term-frequency adjustment.

Comparison levels, first draft:

| Field | Levels (best to worst; "missing" is always present) |
| --- | --- |
| Title | exact after normalisation · numbers differ, otherwise equal · one content word substituted · Levenshtein ≥ 0.95 · ≥ 0.85 · lower |
| Title frequency (TF) | adjusts "exact" by how often the title occurs in the corpus or candidate set |
| Authors | all surnames of the shorter list shared (covers repositories that list only local authors) · ≥ 50% · some shared · none shared · corporate author only (separate, low weight). Keys are surnames robust to initials, "Surname, First" and mixed CJK/romanised lists |
| Year | equal · ±1–2 · differ by more |
| Publication date | same day · same month · same year, different month · differ |
| Venue | same ISSN or journal name (journal) · same repository (TF-adjusted) · different journals · journal vs repository (neutral) |
| Volume, issue, pages | equal · differ (for pages: ranges overlap / differ) |
| Landing page | shared URL or item id · same host, different item id · different hosts |
| DOI | (when not decided in layer B) one side missing |
| Provenance | created the same day on the same host · otherwise |

The parameters are stratified by venue-type pair, either repository/repository or anything else. This lets "same repository" and "same title" mean different things in a repository than in a journal, which is #61's concern, without a hand-written rule.

**Estimation (labels are scarce):**

With the eval set, most parameters can be counted from labels instead of estimated blind:

- **m-probabilities:** counted on the cleaned eval positives, per venue-type stratum.
  - This is the right source for title, year, venue, volume, issue and pages.
  - For authors, m comes from the positives, but u cannot come from the eval negatives, because they are author-disjoint by construction.
- **u-probabilities:** from random record pairs drawn from the trial's `records.csv` and the eval records, plus the trial's candidate pairs. The candidate pairs give hard "looks alike" negatives. Their u needs only the assumption that most retrieved candidates are not duplicates, and it is checked against the adjudicated sample.
- **Generic-title TF:** fitted on the eval negatives, which are 97% exact-title pairs, together with the trial's multi-match arrivals.
- **EM as a cross-check:** Splink's EM over the 93,603 trial pairs, run with Splink (DuckDB backend) **offline only**. The runtime scorer is a small pure-Python lookup table in this package, so no new runtime dependencies.
- **Final check:** the adjudicated trial sample from step 0 overrides any estimate that it contradicts.
- **Cross-check:** fit a discriminative logistic regression on the same level indicators once about 1–2k labelled pairs exist. If it beats Fellegi–Sunter at the operating point, ship it with the same features. The conditional-independence assumption is the known weakness: title and authors are correlated in series.

### Layer D: deciding per arrival, not per pair

The scorer receives the full candidate list, which `Deduper(reference, candidates)` already supports. It returns one decision per arrival:

- **`duplicate`**: exactly one candidate clears the merge threshold, and the second-best candidate is at least Δ below it in match weight;
- **`review`**: one or more candidates fall between the review and merge thresholds, or two or more clear the merge threshold. The second case usually signals a series;
- **`distinct`**: everything else.

The thresholds are calibrated on the adjudicated set, so that merge precision is at least 99%. Recall is maximised subject to that. Each per-pair `PairScoreResult` keeps per-field levels and weights, so every decision can be explained.

## Delivery

Proposed as one PR per step; delivered as a single PR (see "Implementation and results").

- **Step 0: Evaluation harness and labels.** This is unchanged from the November plan, with one addition: an adjudicated trial sample of about 600 pairs. It is stratified by venue-type pair, by created-date band (0 / 1–365 / >365 days), by landing-page relation and by conflict bucket, and it includes non-proposed candidates from multi-match arrivals. Two raters label each pair, with written rules. The harness also cleans the eval set, with every change recorded:
  - move the preprint-version pairs into their own stratum;
  - flag the IRDB/CJK negatives that look mislabelled;
  - split the set into a fitting part and a held-out part by `component_id`, so that pairs from the same work never land on both sides.

  The harness reports 0.2.7's baseline on every set.

- **Step 1: Normalisers and `Paper` inputs (layer A).** This PR is additive and changes no scores. It also fixes the ISSN validator.
- **Step 2: Identifier rules (layer B).** These run alongside 0.2.7 first, and we measure them separately.
- **Step 3: Comparison levels plus the offline estimation notebook/script (layer C).** Parameters are stored as versioned YAML in the package config, with the training-data hash.
- **Step 4: Runtime FS scorer behind `scorer: fs_v1`**, with explanations in `PairScoreResult`. 0.2.7 stays the default.
- **Step 5: Arrival-level decision API (layer D)**, plus a destiny-repository change to call it and to send the new fields.
- **Step 6: Calibrate, compare against 0.2.7 and the logistic-regression cross-check, and switch the default.** This happens only if the step 0 report shows at least 99% precision on adjudicated pairs, and no regression on the ASySD and openalex-scorer-eval sets.

## Implementation and results (2026-12-14)

Steps 0–5 were delivered together in one PR, at the user's request. v2 ships **opt-in**: `scorer: legacy` stays the default, and step 6 (switching the default) waits on the open items below.

### What changed from the proposal

The data forced several changes to the specification. Each one is in the code and its docstrings.

- **Pooled m for authors and venue.** The eval positives describe one kind of duplicate: a repository copy against a journal article. Counted on their own, they gave a *matching* venue a weight of −5 and rated "all authors shared" below "most shared". For these two fields, m is now an even mix of the eval count and the EM estimate on the trial, whose duplicates are mostly re-ingested records.
- **All and most authors are one level**, `half_or_more`, so a partial author list cannot outscore a full one.
- **Weights are shrunk asymmetrically.**
  - Positive weights shrink when few non-duplicates were seen at a level, because u is then uncertain.
  - Negative weights are kept, down to −10. Overstating a negative weight costs only recall.
  - Shrinking both sides by the smaller count had wiped out the strongest evidence: "numbers differ" went from −11.9 to −2.
- **Landing pages only speak when they are decisive.**
  - A shared page or identifier counts for the match; a different item on the same host counts against it.
  - Pages on different hosts give no evidence, because the venue already says the records come from two sources. Counting both double-counted the same fact by about +4 and let recurring columns through.
  - ORCID profile URLs and bare homepages are ignored.
- **Placeholder dates.** A 1 January date stands in for a year-only date, so it is compared by year.
  - Only two precise dates are compared by day: same day, within a month, or different dates.
  - A separate level for equal placeholder dates was tried and dropped. EM rated it +4.8 only because most of the trial's duplicates happen to carry such dates.
- **Generic titles.** "Short" now counts informative words: three or more characters, not stopwords. "Editor-in-Chief's Foreword" is short.
- **Other corrections:**
  - `one_word_differs` needs the replaced word to be a different word, so "method" vs "methods" no longer counts as a conflict.
  - Volume and issue ignore labels such as "No." and "Vol.", and leading zeros.
  - Title numbers ignore spacing ("(10-10)" vs "(1010)").
- **Provenance was not used.** "Created in OpenAlex the same day, on the same host" is OpenAlex-specific, and the same-host landing-page level already carries most of it.
- **Preprint versions (D1) are a rule.** It uses the optional `work_type`.
- **Germplasm accession pairs** ("Abrus precatorius CIAT18071") are relabelled from same to different in the eval set (`accession` stratum). Before relabelling, they made up 3,221 of the 3,264 positives whose title numbers conflict.

### Operating point

The merge threshold is **0.75**, with review at 0.5.

- At 0.75 a merge always needs at least one corroborating signal, on top of title, authors and year: a shared landing page or identifier, the same precise date, or matching volume, issue and pages.
- Title + authors + year + two different repositories alone scores 0.68 and goes to review. On those fields, a re-ingested record and a recurring column ("Veterinarians of the North-West Territories and Alberta", in PubMed Central and in PubMed) are identical. No weight can separate them; only further evidence can.
- At 0.7, recall on the eval set rises to 56%, but five author-disjoint negatives are accepted. Two of them are genuinely different works.

### Results on the held-out halves

| | 0.2.7 | v2 at 0.75 |
| --- | ---: | ---: |
| Eval positives accepted (recall) | 12,572 (20.1%) | 20,239 (32.4%) |
| Eval negatives accepted | 1 of 4,746 | 0 |
| Eval IRDB negatives accepted (labels doubtful) | 68 of 267 | 2 |
| Preprint-version pairs accepted (distinct under D1) | 44 of 3,389 | 0 |
| Trial arrivals merged | 2,916 | 333 |
| ...with the sibling signature (different item, same host) | 1,573 | 0 |
| Trial arrivals sent to review | 2,057 | 414 |

### Hand checks

Claude Code checked random samples of v2's trial merges against every field destiny-repository holds. The verdicts are in `reproduction/labels/trial-merge-checks.csv`.

| Round | Scorer state | Correct |
| --- | --- | ---: |
| 1 | Before the date and landing-page fixes | 75 / 80 |
| 2 | After them | 78 / 80 |
| 3 | Final parameters, fresh sample | **80 / 80** |

Rounds 1 and 2 found the recurring-column and generic-title errors fixed above. Round 3 was drawn after the last change. Even so, 80 / 80 only bounds precision above about 95.5% (one-sided 95%), which does not prove the 99% target. A model checking its own work is no substitute for the two-person adjudication in step 0.

### Still open before switching the default

- **Human adjudication.** Two people should label a stratified trial sample of about 600 pairs, including review outcomes. This is what can confirm the 99% target.
- **The ASySD gold sets.** These are needed to check v2 on biomedical database exports.
  - `same_venue` (two records from one journal) is rare in both datasets, so its weight is shrunk to +0.7.
  - That level is the most common duplicate pattern in such exports.
- **Corpus frequencies.** destiny-repository's candidate set or index could give term-frequency adjustments for titles and venues. The current model approximates them with the short/long title split.
- **destiny-repository changes:**
  - send `venue_type`, `publication_date`, `landing_pages` and `work_type`;
  - call `Deduper.decide()`;
  - route `review` outcomes to a queue.

## Decisions and data

**Decided:**

| ID | Decision | Date | Can be reversed by |
| --- | --- | --- | --- |
| D1 | **A preprint and its published version are distinct.** Every pair with differing DOIs is a non-match, and so are the eval-set pairs where one side is a preprint. This matches destiny-repository's comment on #62. | 2026-12-14 | `preprint_version_is_duplicate` |
| D2 | **A repository copy that lacks its own metadata is a duplicate of the published work.** This covers a record in a repository that has no DOI of its own and lacks some of the published record's bibliographic detail (journal name, volume, issue or pages): typically the green open-access copy of a journal article. It is the same work at another location, not a different version. The eval set labels 76,012 such pairs as the same publication. | 2026-12-14 | `repository_copy_is_duplicate` |

Both decisions are configuration switches, not code paths, so either can be reversed later without refitting the other parts of the model. Each switch changes three things:

- **Labels:** the harness (step 0) relabels the affected eval-set stratum. D1 covers the 6,915 preprint-version pairs. D2 covers the repository/journal pairs where the repository side has no DOI.
- **Rules:** if D2 is reversed, a repository-vs-journal pair with no repository DOI becomes a layer-B "different works" rule. If D1 is reversed, differing DOIs under different registrant prefixes fall back to the model.
- **Parameters:** the affected comparison levels are fitted separately, per venue-type stratum, so that each flip moves only its own stratum's estimates.

The harness reports results under the current setting and under the reversed one, so the cost of each decision stays visible.

Edge case: a repository copy that carries its own DOI, such as a Zenodo or Figshare deposit, is not covered by D2. Its DOI differs from the published one, so D1's DOI rule applies and the pair is distinct.

**Data:**

- **The openalex-scorer-eval v0.1 records and labels.** Received. See `reproduction/` for how to obtain, verify and use each data file; the data itself is gitignored because the repository is public.
- **Still open:**
  - the ASySD gold CSVs;
  - OpenAlex's deleted-works list, a weak "same work" label for re-minted IDs;
  - who adjudicates the trial sample. An LLM can pre-label, with people making the final call.
- **Neither of the first two blocks the plan.** Without ASySD, the biomedical regression check waits until step 6.
