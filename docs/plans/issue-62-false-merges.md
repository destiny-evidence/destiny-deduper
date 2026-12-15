# Plan: reducing false merges found in the OpenAlex trial (#62)

Status: superseded by `scorer-v2-model.md` (2026-12-14), which keeps step 0 and replaces steps 1–6 with a re-specified model. The preprint decision below was reversed on 2026-12-14: a preprint and its published version are distinct. Related: #62, #61.

## Summary

destiny-repository trialled destiny-deduper 0.2.7 on six nightly OpenAlex imports. It proposed 5,799 merges, and many of them were different works. We reproduced every proposed score exactly with the released code. The causes are known and sit in the scorer:

- Most proposals were decided on very few fields. 91% were scored on title, authors, year and venue name only, with no identifier, page or issue to confirm them.
- Disagreement between fields is never counted against a match.
- Repository names are scored as journal agreement.

This plan sets out how we fix these and how we show the fixes work, one PR per step.

## Decisions taken

| Question | Decision |
| --- | --- |
| Are a preprint and its published version (different DOIs) duplicates? | **Yes.** Rules about differing DOIs must not separate them. |
| Operating point | **Precision first.** A merge is destructive. Target ≥ 99% precision on adjudicated pairs at the decision threshold, then maximise recall subject to that. |

## Findings

### Reproduction

We re-scored every pair in the trial package with the code on `main`:

- **Proposed merges:** all 5,799 re-score to exactly the trial probability.
- **Pairs rebuilt from recorded field values:** all 46,852 match exactly.
- **Early-stopped pairs:** these have no recorded field values, so they were rebuilt from records read back on 15 Nov. 9 of 46,751 differ, all through the `volume`-dependent veto. That fits the records having changed after the trial.

### Why the proposals cleared the threshold

- **91% (5,277) of proposals were scored on four fields only:** title, authors, year and journal. The highest score these can give is 0.919. Clearing 0.85 needs a weighted sum of at least 20.42 out of a possible 21.12, so the pair passes if:
  - the title's Levenshtein similarity is about 0.94 or higher with every other field exact, or
  - the joined author string's Jaro-Winkler score is about 0.81 or higher with the title exact.
- **90% are pairs where both venues are repositories.** Here the "journal" agreement is a shared repository name (#61). Without that credit, the four fields top out at 0.32.
- **A disagreeing field scores 0, the same as a missing one.**
  - Different years, issues or DOIs cost at most their weight, or a ×0.9 factor for DOIs.
  - `volume` is not in the model.
  - PMID, publication date and landing page are not sent to the scorer.
- **Authors are compared as one joined string with Jaro-Winkler.**
  - Different people score 0.4–0.6, for example "Manuel Moral" against "Manuel Payno".
  - The same people in a different format score low: non-breaking spaces, "Surname, First", or Unicode hyphens.
- **The weights were fitted on ASySD biomedical gold sets.** These are database exports of journal articles, very different from OpenAlex repository records.

### Failure modes among the 5,799 proposals

The first rule that matches assigns the bucket.

| Bucket | n | Examples |
| --- | ---: | --- |
| Title numbers differ | 2,231 | "Carta de enero 10 de 1843" vs "Carta de enero 4 de 1843" |
| Title words differ | 477 | "I/II semestre", "Huila/Cauca", "Duplicada/Triplicada" |
| Both DOIs present and different | 240 | consecutive DOIs, or the same chapter from two editions |
| No author surname shared | 222 | letters with the same title from different senders |
| Issue or year differs | 26 | |
| No conflict on scored fields | 2,603 | mostly genuine duplicates; some generic or serial titles such as "Ophthalmology" |

About 3,190 proposals (55%) carry a conflict the scorer saw but gave no weight to.

### Simulated effect of targeted changes

These figures use weak labels:

- **likely same** = the two records share a landing-page URL (705 pairs).
- **likely different** = one of the conflict buckets above (3,179 pairs).

| Change | Still proposed | Likely same kept | Likely different kept |
| --- | ---: | ---: | ---: |
| Baseline | 5,799 | 705 | 3,179 |
| No journal credit when both venues are repositories (#61 alone) | 581 | 17 | 322 |
| Title-number conflict, DOI conflict and surname-keyed authors, combined | 3,006 | 695 | 421 |

- **The targeted changes are precise.** They remove 87% of likely-different pairs and lose about 1.4% of likely-same pairs.
- **The #61 change alone also discards almost all likely-same pairs.** Repository records have nothing else to match on, so it must land with replacement evidence and a refit.
- **Arrivals with two or more candidates over the threshold** drop from 4,047 to 184 under the combined change.

## Steps

Each step is one PR against `main`, with tests. No step is merged until the evaluation from step 0 shows it meets the operating point.

### Step 0: evaluation harness

**Why it comes first.** Every step after this trades false merges against missed duplicates. Today we can only measure one side:

- The trial tells us about false merges, and only through weak labels.
- It tells us nothing about duplicates we would stop finding.

Without a fixed, repeatable measurement of both, we cannot tell whether a change helps, or confirm the precision target. #61 also requires the effect on recall and false merges to be reported on an evaluation set, with the way its labels were adjudicated stated.

**What it is.** A script and module, extending `destiny_deduper/algorithm/evaluation.py`. It takes:

- a labelled pair set: two records and a label per row;
- a scorer configuration: weights, thresholds, which rules are enabled.

Every run records the package version and configuration hash, so results can be compared between branches. It reports, overall and per stratum:

- **precision, recall and F1 at the decision threshold**, with a precision–recall curve;
- **pairs whose label changed against a baseline run**, listed so a reviewer can read them;
- **early-stop rule firing rates**, split by true label, to show how often each rule vetoes real duplicates;
- **the multi-candidate rate** on trial arrivals: arrivals with more than one candidate over the threshold. This needs no labels.

Strata: venue-type pair, DOI present on both / one / neither side, and the title-similarity band.

**Evaluation sets.**

1. **ASySD gold sets** (`srsr`, `cardiac`, `depression`, `diabetes`). These are the data the current weights were fitted on, and they guard against regressions on biomedical database exports. Status: the notebooks expect them under `notebooks/data/`; we need a copy.
2. **openalex-scorer-eval v0.1** (150,730 pairs), from #61.
   - Labels are automatic. Same-publication pairs share an ORCID or a landing-page identifier. Different-publication pairs have disjoint ORCIDs and no overlapping author names.
   - The venue types for every `pair_id` are in hand.
   - Status: we still need the pair set itself (records and labels).
   - Its different-publication pairs share no author names, so they are easy negatives. It measures recall well and false merges weakly.
3. **Silver title-veto pairs** (474 same-publication pairs). These are real duplicates that the current title vetoes reject, and they are a direct check that new title rules do not reject more. Known issues:
   - **Label noise.** 77 rows are plant-germplasm accession records, e.g. "Desmodium heterocarpon CIAT23680", where one record is labelled the same as up to seven different accession numbers. These look like different works and need adjudicating before use.
   - **Excel artefacts.** Some page ranges were converted to dates (e.g. `10-Jan`). The file needs re-exporting without Excel, or reading with all columns as text from the original source.
4. **Adjudicated trial sample** (new, about 300–400 pairs). This covers the hard negatives the other sets lack.
   - Draw it from the trial's proposed merges and multi-candidate pairs, stratified by failure-mode bucket, landing-page relation and venue type.
   - Two people label each pair independently, using the landing pages and full records, with a third resolving disagreements.
   - Record the adjudication rules alongside the labels.
   - This is the set the precision target is checked on.

**Done when:**

- the harness reproduces 0.2.7's numbers on every available set;
- the baseline report is committed;
- the adjudicated sample exists with written labelling rules.

### Step 1: title-number conflict rule

Add an early-stop rule. It generalises the existing part-number rule. It fires only when all of these hold:

- the DOIs do not confirm a match;
- after stripping markup (HTML, MathML) and folding Unicode, both titles contain numbers (digit runs, or standalone Roman numerals II–XII);
- neither number set is a subset of the other. This allows added subtitles and prefixes such as conference paper codes;
- the titles' digits, joined, differ. This allows spacing variants such as "Si(5512)" vs "Si(5 5 12)".

Measured so far:

- **Trial:** catches 2,209 proposals, 4 of which share a landing page. At least one of those 4 is a different work: project deliverables D7.22 and D7.10 sharing a project homepage.
- **Silver set:** flags 52 of 474 pairs, all of them germplasm accession pairs whose labels are in doubt.
- **Without the subset and markup handling,** the rule would wrongly flag MathML-titled physics papers and titles with an added subtitle.

### Step 2: conflicting DOIs

Replace the ×0.9 factor with an early stop when both DOIs normalise and differ under the **same registrant prefix**, unless they are punctuation or version variants. Version variants such as `.pubN` already have a rule.

Pairs with different prefixes are left to the other fields, because a preprint and its published version are duplicates by decision. Of the 240 trial pairs, 204 have the same prefix.

The edge case to test: `10.31381/aulaciencia.vi16.5601` vs `10.31381/aulaciencia.v12i16.5601`. Either tolerate a small edit distance within the same prefix, or accept the loss.

### Step 3: author comparison

Replace the joined-string Jaro-Winkler with a per-author comparison.

- **Normalise:** fold Unicode and NBSP, unify hyphens, split on `|` and `;`, and read the "Surname, First" form.
- **Match:** two authors match when either one's surname is among the other's name tokens. The score is the matched share of the shorter author list.

Matching on any shared name token was tried and is too lenient: shared first names match.

This should also recover true duplicates that differ only in name format. The current weight was fitted on the old score, so step 5 should refit it.

### Step 4: venue type (#61)

- Add an optional `venue_type` to `Paper`, using the OpenAlex source types.
- When both venues are repositories, the pair gets no journal credit.
- Re-check the partial credit that a journal name gets against a repository name.
- A record without a venue type scores exactly as today.

This lowers recall on repository records sharply, so it ships with step 5, or behind configuration until then.

### Step 5: refit on OpenAlex-like data

- **Encode each field as agree / disagree / missing**, so disagreement lowers the score and missing data does not.
- **Add `volume`**, and add `publication_date` and PMID once destiny-repository sends them.
- **Add a venue-type interaction.**
- **Add a title-informativeness term**, so that short or generic titles such as "Editorial", "Book Reviews" or single-word titles earn less.
- **Fit on the step 0 sets and calibrate the threshold** to the precision target.

### Step 6: remaining title-word substitutions

Near-identical titles that differ by one content word ("Huila" vs "Cauca") make up 355 trial pairs left after steps 1–3. A rule is riskier here because of typos, so it is only added if the evaluation supports it.

### Outside this repository

Suggestions for destiny-repository:

- treat an arrival with more than one candidate over the threshold as ambiguous, and do not merge it automatically;
- send landing pages, full publication dates and PMIDs to the scorer.

## Other defects found

All three are fixed in #63.

- **`Paper.check_valid_issn` never ran.** `@classmethod` was applied above `@field_validator`, so the validator was not registered. Its regex also ended in `$.` and could never match, so any string was accepted as an ISSN. Fixed: the validator now runs, and an invalid ISSN is dropped.
- **`Deduper.dedupe_weighted` duplicated `score_pair`.** It hard-coded the 0.9 DOI factor instead of reading the config, and the README and `deduplication_workflows.md` pointed users to it. Fixed: it is deprecated and delegates to the legacy `score_pair`, and both documents now use `score_pair`.
- **`compare_openalex_id` compared IDs with Jaro-Winkler,** so consecutive IDs looked similar. It was unweighted, but would have misled if it were ever weighted. Fixed: IDs are compared exactly.

## Open items

- A copy of the ASySD gold CSVs.
- The openalex-scorer-eval v0.1 pair set itself. We have its venue types only.
- Adjudication of the germplasm accession rows in the silver set, and a clean re-export of that file.
