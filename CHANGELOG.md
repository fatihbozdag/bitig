# Changelog

## 0.3.3 (2026-12-28)

No result changes.

### Fixed

- **Installing the `cluster` and `bayesian` extras with `uv`** on Python 3.12 or later. After NumPy
  2.6.0 (2026-12-28), `uv` chose an old Numba or PyMC, and the extra failed to install or import.
  Both extras now require `numba>=0.60`. `pip` was not affected. With bitig 0.3.2, add the limit
  yourself: `uv pip install "bitig[cluster]" "numba>=0.60"`.

## 0.3.2 (2026-12-23)

Remediation of the 2026-09-26 audit (`design/audit-2026-09-26.md`) and of a follow-up audit in
December 2026. Several changes alter numbers bitig produces or refuse inputs it used to accept;
they are marked **[results]** and **[breaking]**.

### What to re-run

Everything in this section except the last group replaces numbers that were wrong or not comparable.
The sections after it list further result changes, marked **[results]**.

| If you used | Re-run |
|---|---|
| Any texts with decomposed accents (NFD, common in files from Macs or PDF tools) | yes |
| Function words or text distortion on Turkish, German, Spanish or French texts | yes |
| Text distortion on texts with typographic apostrophes (`’`), in any language | yes |
| Function words on texts with single-quoted passages | yes |
| The Turkish example corpus (`examples/turkish_seyfettin`) | yes |
| Readability on Turkish, German, Spanish or French texts | yes |
| POS, dependency or sentence-length extractors on non-English texts without `spacy_model=` | yes |
| `DependencyBigramExtractor` in any language | yes, and refit models |
| `CategorizedCharNgramExtractor` or `classify_ngram` | yes, and refit models |
| Character n-grams, POS or dependency features on files of which some start with a byte-order mark | yes |
| Distortion on the GUI Forensic page with a language other than English | yes; the old results are not valid |
| Unmasking, in Python or on the GUI Forensic page | yes, and set cut-offs again |
| General Impostors (`kind: verify`, Cases) with unequal numbers of documents per author | yes |
| General Impostors on the GUI Forensic page or with `bitig.forensic.GeneralImpostors`, with two or more known documents | yes |
| General Impostors on the GUI Forensic page with character 3-grams (the default) | yes |
| General Impostors in either place, with known and impostor texts of different lengths | yes, on excerpts of equal length |
| Likelihood ratios from `CalibratedScorer` with Platt scaling (the default) | yes, refit first |
| A consensus tree or figure with `subsample` below 1 (the default) or `support_threshold` below 0.5, or any consensus figure | yes |
| An existing Case or `study.yaml` with most frequent words | no; see *Upper and lower case* |

**Languages other than English**

- **[results]** The German, Spanish and French function-word lists contain the common contractions
  (`im am zum zur vom beim ins`; `al del`; `au aux` and the `auquel` / `duquel` forms), and French
  also `ne`, `n'` and `t'`. In French, the verb after `n'` and `t'` (`n'est`, `t'ai`) is counted
  too. Eighteen French entries that could never match and the English `the` and `and` in the German
  list are gone. Text distortion uses the same lists.
- **[results]** The Turkish function-word list no longer contains a corrupted second `bir` that took
  all its counts, so that the `bir` column was always 0.
- **[results]** The Turkish function-word list no longer contains 49 suffixes, copula fragments and
  content words that came from the way the treebank splits words (such as `di`, `dır`, `tim`, `dik`,
  `sam`), and `mü` is added next to `mi`, `mı` and `mu`. The list has 151 words. Text distortion uses
  the same list. Burrows distances change most because they average over the list: on the 28 stories
  of the Turkish example the mean distance rises from 0.62 to 0.79, and 3 stories get a different
  nearest neighbour. Set thresholds on Turkish function words again.
- **[results]** The Turkish example corpus contained 1,062 undecoded HTML entities (`&acirc;`,
  `&mdash;` and others), which were counted as words such as `acirc` and `mdash` and split words such
  as `mâbed`. They are decoded, and `fetch_corpus.py` decodes them in new downloads. The Ward clusters
  in the tutorial changed. If you downloaded the stories yourself, delete `corpus/*.txt` and fetch
  them again, because existing files are kept.
- **[results]** Bezirci-Yılmaz uses the average number of words with 3, 4, 5 and 6 or more syllables
  per sentence, as the 2010 paper defines it. It used shares of all words, so scores were far too low
  (by a factor of about 2.7 on the 28 stories of the Turkish example). Recompute reported scores and
  thresholds.
- **[results]** Turkish syllable counts include â, î and û: `hâlâ` has 2 syllables, not 0.
- **[results]** The Spanish syllable counter counts the word `y`, separates hiatus (`día`, `país`,
  `leer`, `poeta`) and treats the u of `que, qui, gue, gui` as silent. Fernández-Huerta and
  Szigriszt-Pazos scores fall by about 5 points.
- **[results]** `PosNgramExtractor`, `DependencyBigramExtractor` and `SentenceLengthExtractor` (Python
  only) take the model from the corpus language, and Turkish is parsed by Stanza. They applied the
  English model to every language. You may need to install the model for your language. English
  values do not change because of this, but the provenance hashes of these extractors do.
- The same three extractors accept `language=`. `spacy_model=` still names the model and is loaded
  by spaCy. A language bitig does not know needs `spacy_model=`; it was tagged as English.
  **[breaking]**
- **[results]** GUI Forensic page: with distortion on, the questioned text is masked with the word
  list of the language selected on the page. It was always masked with the English list while the
  known and impostor texts used the right one, so the texts looked different whoever wrote them.
- **[results]** `Unmasking.verify` keeps the language of its `Corpus` inputs, so
  `FunctionWordExtractor` and other language-dependent extractors no longer use English silently. Two
  corpora of different languages raise `ValueError`. Plain strings, most-frequent-word and character
  n-gram features do not change. **[breaking]**

**Text encoding, function words and readability**

- **[results]** Texts with decomposed accents (NFD) give the same features as composed text (NFC) in
  every extractor, Zeta, General Impostors, Rolling Delta, consensus trees and text distortion. Words
  were split at each accent (`été` became `e`, `te`): 8 to 10% extra tokens in French, German and
  Spanish texts. With half of 18 French texts decomposed, nearest-neighbour author matches with 300
  most frequent words fell from 12 to 8.5 on average. Readability and syllable counts are the same for
  both forms too; Ateşman was about 21 points too high on decomposed text and Kandel-Moles about 9.
  Corpus hashes do not change. New: `Corpus.to_nfc()`.
- **[results]** A byte-order mark at the start of a text file is no longer a character of the text
  (`load_corpus`, Cases, the questioned text on the GUI Forensic page). It appeared in character
  n-grams and stuck to the first word read by the parser. Corpus hashes of corpora with such files
  change. Distances with character trigrams moved by at most 0.2% in a test on 18 French texts.
- The two changes above do not affect the custody checks or seals of existing Cases (seals made by
  0.3.1 and earlier fail for another reason, see *Forensic Lab*). A new run or fork of a Case with
  decomposed or byte-order-marked evidence can give other results than the signed run.
- **[results]** Text distortion recognises the typographic apostrophe like the straight one, so
  `don’t` stays in clear; it became `***’*`. The output keeps the apostrophe of the text.
- **[results]** Text distortion keeps French elided function words (`l'`, `d'`, `qu'`, `jusqu'` and
  others) and treats the word after them separately: `l'homme qu'il a vu` becomes
  `l'***** qu'il a **`. On 18 French texts the share of letters left in clear rises from 27.6% to
  31.3%.
- **[results]** `function_word` features count a word directly before a closing single quotation mark
  (`'I know what it is'`). Quotations that contain a double quotation mark, another loose apostrophe or
  a paragraph break are not recognised, and English `an'` (and) and `a'` (have) are not counted as
  articles. The effect is small: none on the Federalist, French, Spanish or Turkish texts tried, 14
  more matches in five English novels, 24 in 20 German texts.
- **[results]** German, Spanish, French and Turkish readability no longer count a fragment without a
  word, such as a closing quotation mark, as a sentence. Long texts change little (Ateşman by 0.15 on
  average on the Turkish example stories), short texts that end in a quotation more (mean
  Flesch-Amstad of 384 quoted German sentences: 82.0 before, 78.4 now).
- **[results]** French syllables: `aî` and `oî` are one syllable (`maître`, `boîte`), and so are `iè`
  and `ié` (`première`, `moitié`) except after a consonant + r or l (`prière`, `oublié`). Kandel-Moles
  scores rise by about 0.5 points (at most 1.1 on 90 excerpts of 1,000 words). Against Lexique 3.83,
  96.9% of running words are counted correctly (96.1% before).
- **[results]** German syllables: the u of `qu` is silent (`Quelle` has two). Flesch-Amstad changes by
  0.04 points on average, at most 0.35.
- **[results]** `DependencyBigramExtractor` (Python only) no longer returns `lemma|ROOT|lemma` columns,
  one per sentence root. Refit models that use it; saved column lists no longer match. **[breaking]**
- **[results]** `CategorizedCharNgramExtractor` and `classify_ngram` treat punctuation next to an n-gram
  as a word boundary: "ing" in "running," is a `suffix` (before: `mid_word`), and "the" in "the," a
  `whole_word`. An apostrophe or hyphen between two letters stays inside the word. N-grams that span a
  line break, tab or no-break space are `multi_word` (before: `space`), but remain different features
  from those with a space. On the Federalist papers the share of `suffix` 3-grams rises from 7.8% to
  9.5%.
- The documentation lists where the n-gram categories differ from Sapkota et al. (2015), and has new
  notes on gaps in the English function-word list, text length in Zeta, questioned texts in the
  vocabulary of `bitig run` and Cases, the language of Cases, and typographic punctuation. Cases run as
  English unless `preprocess.language` is set by hand: set it and re-run a non-English `bayesian` case,
  or a custom case with function words or readability.

**Verification and likelihood ratios**

- **[results]** Corpus-level General Impostors (`bitig run` with `kind: verify`, Cases): when authors
  have different numbers of training documents, each iteration draws the same number for the
  candidate and every sampled impostor, and measures `cosine` from the mean of the drawn documents.
  Before, the document counts alone moved the score: with
  `burrows`, a candidate with 8 documents against impostors with 1 "verified" all 300 unrelated
  texts of a simulation, and now 6. Runs with unequal counts give a `UserWarning` and record
  `training_documents_per_author` and `documents_drawn_per_author` (smallest and largest number
  drawn). Scores for equal counts do not change.
- Two limits remain. An author with a single document costs much power: with novels, the true author
  was verified in 143 of 240 trials with four documents per author, but in only 39 of 240 when each
  impostor author had one document and the candidate eight. And `verified` is
  not a test at the 5% level: with four documents per author, the default threshold verified 8% of
  unrelated texts in the simulation and 18% with novels.
- **[results]** `CalibratedScorer(method="platt")`, the default: the likelihood ratio no longer
  depends on the units of the scores. The same 48 trials gave a top log10 LR of 0.75 on a 0–1 scale
  and 6.62 on a 0–100 scale; now both give 1.68. Scores are standardised and fitted without a penalty
  on Platt's smoothed targets, and |log10 LR| is capped at log10 of the number of calibration trials,
  with a warning, as for isotonic. LRs from scores between 0 and 1, such as General Impostors scores,
  usually become larger, and LRs from scores on large scales smaller. `log_lr_cap_` is no longer
  `None` for Platt after `fit`. A fitted Platt scorer pickled by an older version is refused when
  loaded; fit it again.

**Document-level General Impostors (`bitig.forensic.GeneralImpostors`, GUI Forensic page)**

- **[results]** Each iteration compares the questioned document with one known document drawn at
  random (`aggregate="single"`, the new default) instead of with the mean of all known documents. With
  the mean, the score depended on the number of known documents: without author differences, four
  known documents gave 0.06 (cosine on z-scores), 0.84 (cosine on relative frequencies) and 0.94
  (minmax) against a chance level of 0.20; now all three give about 0.20. Refit any `CalibratedScorer`
  trained on such scores. This change does not affect scores with exactly one known document,
  `kind: verify` or Cases.
- **[results]** Scores of true authors are less extreme than before with several known documents, and
  more so with each added document. Do not reuse a fixed cut-off; calibrate on trials with the same
  number of known documents as the case.
- `aggregate="centroid"` and `aggregate="nearest"` must be asked for explicitly, and give a
  `UserWarning` with more than one known document. **[breaking]**
- The result reports `values["chance"]` = `1 / (1 + impostors per iteration)`, the average score
  without an authorship signal. It holds when known and impostor documents are about equally long and
  the impostors resemble the questioned text, and is left out for `centroid` and `nearest` with
  several known documents.
- Not corrected: unequal lengths of known and impostor texts shift the score, in earlier versions too
  and also with one known document. On English novels with raw character 3-gram counts, the GUI
  page's default in earlier versions, known texts of 5,000 words against impostors of 1,500 raised the
  mean score of unrelated texts from 0.22 to 0.64. The page now shows both median lengths; use
  excerpts of equal length.
- **[results]** The GUI Forensic page uses z-scored character 3-grams by default (before: raw counts).
  On English novels this separates authors better: AUC 0.87 against 0.79 with four known texts, 0.78
  against 0.68 with one. Unrelated texts no longer score high when the known text is longer: 0.14 on
  average instead of 0.61 with one known text of 5,000 words against impostors of 1,500 (chance 0.20).
  Do not compare old and new scores. The choice of the most frequent words was already z-scored.
- With this default, known texts longer than the impostor texts lower every score, the true author's
  included: with four known texts of 5,000 words and five impostor texts of 1,500, true authors scored
  0.11 on average, below chance (0.25). Do not read a low score as evidence against the candidate when
  the lengths differ. With only the 500 or 2,000 most frequent 3-grams (`max_features` in the API) and
  one known text, the scores rise instead; the documentation has a table.
- **[results]** An exact tie goes to the impostors here and in `kind: verify` and Cases. The
  alphabetical order of the author names decided it in `kind: verify` and Cases, and rounding decided
  it in `bitig.forensic.GeneralImpostors`. Re-run only if the same text was filed under the candidate
  and an impostor; 232 other scores on the Federalist papers did not change.

**Unmasking**

- **[results]** `bitig.forensic.Unmasking` follows Koppel, Schler & Bonchek-Dokow (2007): features are
  removed inside each cross-validation fold, both sides are balanced by 5 random draws, and the
  classifier is a linear SVM. Before, the removed words were chosen on all chunks, so two texts from
  one source fell far below 50 % (0.46 to 0.13 in a simulation at 10,000 words per side), and unequal
  lengths passed as accuracy (0.91 for 5,000 against 50,000 words from one source). Do not mix old and
  new numbers; new results carry `procedure: "ks2007"`. Look first at conclusions that relied on
  "large drop = same author" with unequal lengths, texts under 5,000 words or a small feature set.
- **[results]** The main score is `accuracy_mean`, the mean of the curve: low = more same-author-like.
  For `CalibratedScorer` use `1 - accuracy_mean`. `accuracy_drop` stays as a descriptive number; a
  large drop no longer means "same author". bitig ships no threshold.
- `Unmasking.verify` raises `ValueError` when the shorter side has fewer than 5,000 words.
  `allow_short=True` runs it anyway and is recorded in the result. From 5,000 to 9,999 words it warns.
  **[breaking]**
- It also warns when a corpus contains documents shorter than `chunk_size`. Each becomes one short
  chunk, which tends to lower the score and so looks like "same author". Join short texts first.
- `accuracy_curve` has `n_rounds + 1` points. It stops when the features run out and is no longer
  padded; `n_rounds_measured` says how far it got. `elimination_counts` replaces
  `eliminated_per_round`. An extractor that gives no more than `2 * n_eliminate` features raises
  `ValueError`. **[breaking]**
- `Unmasking.verify` works on a copy of the extractor you pass and no longer fits the original.
  **[breaking]**
- New values: `curve_sd_over_resamples`, `n_q_words`, `n_k_words`, `n_chunks_used_per_side`,
  `warnings`. New arguments: `n_resamples` (default 5) and `allow_short`.
- **[results]** The GUI Forensic page uses the 250 most frequent words or character 3-grams, z-scored
  (before: 500 words, or all 3-grams as raw counts). It shows the mean accuracy first, with warnings,
  text sizes and a note that the score is not a verdict. A tick box allows texts under 5,000 words.

**Consensus trees**

- **[results]** Bootstrap consensus trees (`bitig consensus`, `kind: consensus`, `BootstrapConsensus`)
  list every document exactly once. With the default `subsample` of 0.8, clades that contradict each
  other could all enter the tree, so the Newick file repeated documents (5,190 entries for the 71
  papers of the Federalist example) and tree programs could reject it. Clades with support strictly
  above `support_threshold` are now taken in descending support, skipping any that contradicts one
  already taken. A clade must also have been possible in at least a tenth of the trees, and in at
  least two. The rest stays unresolved. Trees made with `subsample: 1.0` and a `support_threshold` of
  0.5 or more do not change, unless the run built only one tree. A warning says when a small
  `subsample` leaves no clade that meets this minimum.
- **[results]** The support of a clade is the fraction of trees containing all its members in which it
  appears; a subsample's root no longer counts as a clade.
- **[results]** The consensus figure (`consensus_tree.png`, `plot_bootstrap_consensus_tree`) shows the
  same tree as the Newick string, and each percentage is the support of the clade it stands on. The
  figure came from a separate clustering and its percentages were not clade support; do not cite
  percentages read from older figures. It is now horizontal and grows with the number of documents,
  and unresolved groups share one vertical line.
- New: consensus results contain `consensus_clades`, the clades of the tree with their members,
  support and number of eligible trees. Pass it to `plot_bootstrap_consensus_tree(..., clades=...)`.
  Results from older versions lack it and still plot, with a warning. `min_support_annotate` defaults
  to 0, so every drawn clade is labelled.

**Upper and lower case (existing work stays valid)**

- **[results]** New Cases (`delta_attribution`, `exploration`), new studies saved from the GUI Study
  page (most frequent words and word n-grams), the GUI Forensic page with most frequent words, and
  new `bitig init` projects count "The" and "the" as the same word, like the command-line methods.
  They write `lowercase: true` explicitly. Attributions can differ from those of an earlier case or
  study on the same texts: on the Federalist papers, No. 55 moves from Hamilton to Madison with the
  default Delta recipe. Keeping case apart was a legitimate choice, not an error; the change makes the
  entry points agree and does not make attribution more accurate. General Impostors, Zeta and
  function words have always ignored case.
- This change does not require anyone to re-run an existing case or study. Cases made by earlier
  versions keep their `study.yaml` and their upper/lower-case setting, and so do their forks. Other
  entries can still apply, such as the equal draws for General Impostors cases. To compare an old Delta or
  exploration case with a new one, or with `bitig delta`, turn on *Ignore case* in its recipe drawer
  and re-run it; fork a signed case first. In an existing `study.yaml`, add `lowercase: true` to the
  `mfw` feature. Scores from the GUI Forensic page with most frequent words are comparable with new
  ones only after repeating the verification there.
- Choosing another recipe for an existing case (`Case.change_recipe`, or *Save* in another recipe's
  drawer) applies the new setting. Custom studies are stored as written.
- The recipe drawer and the GUI Study page have an *Ignore case* switch. For an older case the drawer
  shows the value in force and does not change it unless you do. New
  `bitig.recipes.new_case_overrides`; `resolve_recipe(recipe_id)` without overrides still returns the
  settings of older cases.

### Forensic Lab (Cases)

- Case runs analyse only registered evidence, re-hashed as it is read; every recipe runs
  end-to-end. The verification recipe needs a *Candidate author*. **[breaking]**
- `verify_seal` rejects stripped or downgraded HMAC signatures; a supplied key always
  requires a valid signature. **[breaking]**
- Signing requires registered evidence, intact custody, an unedited `study.yaml` and a
  run computed on the current case state; signing is atomic. **[breaking]**
- The seal covers every run output (`run_manifest`). Seals made by 0.3.1 and earlier
  fail verification as "legacy seal". **[breaking]**
- Export refuses a signed case whose seal no longer verifies.
- New: `bitig case add-evidence` (checks every path before registering any file),
  `bitig case reacknowledge` (sealed custody log),
  `bitig case fork --acknowledge-mismatch`.
- HMAC signatures (scheme 2) cover the whole `signed.json` payload, signer included;
  `verify_seal` cross-checks the signer in `case.json`. A Null-plugin seal is reported as
  "UNSIGNED — not tamper-evident", never "seal verified". The GUI verify dialog takes a key.
- A stale `Case` handle can no longer overwrite a newer `case.json` (e.g. un-sign a case
  signed elsewhere); it raises before any file is written and must be reloaded. A failed
  `add_evidence`, `set_param`, `change_recipe`, create or fork leaves nothing half-done behind.
- `bitig case list` / the GUI list unreadable cases instead of failing on the first one.
- Reports no longer call a General Impostors score a likelihood ratio, and show one
  score per questioned document instead of the maximum.
- New `bitig case run <id>`: runs a case from the CLI with the same guards as the GUI
  (exit 0 succeeded, 1 partial or failed, 2 blocked).
- `bitig case verify` exit codes: 0 verified (valid HMAC), 1 not signed, 2 broken,
  3 intact Null seal (not tamper-evident), 4 HMAC seal that cannot be checked without a key
  ("CANNOT VERIFY" instead of "SEAL BROKEN"). `$BITIG_SIGNATURE_KEY` alone no longer fails
  a Null seal; an explicit `--key` still requires a valid HMAC. `SealVerification.status`
  exposes the outcome. **[breaking]** (scripts that treated exit 0 as success for Null seals)
- `Case.set_param` no longer freezes the auto-filled verify `target_ids` into the overrides,
  so questioned documents added later are analysed. A target list that does not match the
  questioned evidence now blocks the run with a clear message instead of failing every method.
- Signing is also refused when the files of the latest run changed after it was recorded (for
  runs recorded from this version on), when a `result.json` is missing or unreadable, and when
  unregistered files lie under `evidence/`. **[breaking]**
- Forks keep the custody history: `forked_from` carries the parent's custody log and its own
  lineage, and the report prints it.
- `perform_run` returns `failed` when the case changed during the run; `runs/latest` moves only
  after the run is recorded. New `Case.latest_run_is_current()`.
- Evidence that is not UTF-8 is named in the run error, and a candidate name with stray spaces is
  caught before the run. Malformed `case.json` and `signed.json` files give a clear error or a
  broken seal instead of a traceback.
- `Case.set_param` refuses parameter names from bitig 0.3.1 and earlier (e.g.
  `features[mfw].top_n`), which it silently ignored, and names the current one. **[breaking]**
- Case files use LF newlines and POSIX paths on Windows. The exploration recipe's PCA plot
  groups by author.
- A forensic report never describes another method's result as a General Impostors verification;
  when verification produced no result it says so.
- Reports name the other methods of the run and the ones that failed, and drafts carry a
  "Results out of date" banner when the case changed after the latest run.
- Research reports show the nearest candidate per document (Delta, Bayesian; uncalibrated), the
  top Zeta words and evidence hashes, and label resubstitution accuracy "(in-sample)".
- `build_forensic_report` warns about `lr_summaries` keys that match no result and prints only the
  LR form (`lr` or `log_lr`) that was supplied. `lr_from_values` accepts numpy scalars; a very
  large |log LR| no longer crashes it or gets dropped and is shown as a power of ten.
- GUI cases: choosing another recipe takes effect on Save only, and rejected Custom studies are
  explained. The Evidence step lists unregistered files. Findings and Report warn when the latest
  run is from an earlier state of the case; this replaces the "● reproducible" label, which was
  always shown. A new case needs a title and an examiner.

### Methods and metrics

- **[results]** General Impostors samples `ceil(sqrt(pool))` impostors per iteration
  (was 1) and its `verified` threshold must exceed chance.
- **[results]** Isotonic calibration adds one pseudo-trial per class, caps
  `|log10 LR|` at `log10(n)` and needs >= 20 trials per class.
- **[results]** `CalibratedScorer.predict_log_lr` divides out the calibration set's prior
  odds (`prior_target_`), so LRs no longer depend on its class balance.
- **[results]** `c@1` and `F0.5u` follow the PAN evaluator: only `p == 0.5` is a
  non-answer, and every non-answer counts in F0.5u.
- **[results]** MFW z-scores use `count / document token count` (was: counts
  renormalised over the retained vocabulary). Delta, PCA, General Impostors and
  rolling Delta values change.
- **[results]** `bitig run` honours `preprocess.language`; the study seed reaches every
  stochastic method.
- **[results]** `Corpus.hash` binds texts to ids and metadata (scheme 2, recorded as
  `Provenance.corpus_hash_scheme`).
- **[results]** `FunctionWordExtractor(scale="zscore")` z-scores relative frequencies (it
  returned raw counts); English contractions and French elided forms in the bundled lists
  now match. Character/word n-gram `zscore` uses relative frequencies; new
  `max_features` caps their vocabulary.
- **[results]** Lexical diversity: undefined values are NaN with a warning (HD-D below 42
  tokens, MTLD without a complete factor, Yule's I for all-unique text) instead of 0 or a
  token-count floor; Yule's I uses the canonical `V²/(M2 − V)`. `bitig run` refuses NaN
  features.
- **[results]** German and French readability count syllables as vowel nuclei instead of
  hyphenation points, which undercounted (Abend, Oma, ami, école = 1). On gold lists of
  111 German and 147 French words, 96% are correct in each language.
- **[results]** `HierarchicalGroupComparison` uses `sigma_group` for the author spread (it
  was created but unused) and standardises each feature, returning the mean/SD used.
  `BayesianAuthorshipAttributor` rejects negative or NaN input at predict time too.
- Feature provenance hashes bind the training corpus and the fitted vocabulary: the same
  config fitted on different texts used to give the same `provenance_hash`. Every feature hash
  changes value once (ported from #57).
- The spaCy parse cache key includes the loaded pipeline's version, so upgrading a spaCy
  model package no longer reuses stale parses (Stanza model upgrades are still keyed only
  by the `stanza` library version), and a checksum-valid entry that cannot be decoded
  is dropped and re-parsed instead of failing the run. Existing caches are re-parsed once
  (ported from #57).
- **[results]** Turkish dotted capital İ no longer fragments tokens: `str.lower()` turns
  "İ" into "i" + U+0307, so "İstanbul" split into "i" + "stanbul" and "İçin" counted as a
  different word from "için". Every lowercasing tokenizer (MFW, Zeta, function words,
  lexical diversity, dependency bigrams, word n-grams, Sapkota character n-grams,
  Stamatatos distortion) now folds case with `plumbing.textnorm.fold_lower`. English
  results are unchanged; the Turkish tutorial's PCA and Ward numbers are updated from a
  re-run (ported from #57).
- **[results]** Unmasking merges a trailing chunk shorter than half `chunk_size` into the
  previous chunk instead of counting it as a sample.
- **[results]** Classification CV refits the feature extractor inside each training
  fold (`bitig classify`, `kind: classify`). The Bayesian runner reports
  `resubstitution_accuracy` (was `accuracy`).
- `loao` cross-validation is refused everywhere when the groups are a relabelling or a coarsening
  of the target (each class in only one group), where accuracy is 0 by construction. **[breaking]**
- `bitig run` exits 1 if any method failed (listing them; `error.txt` holds the
  traceback) and refuses a run directory holding a previous run unless `--overwrite`, which removes
  the previous outputs only once the new corpus and features are ready.
  **[breaking]**
- English readability never triggers an NLTK download; a missing cmudict raises with the
  install command (`python -m nltk.downloader cmudict`). Provenance records library
  versions and a cmudict checksum, and no longer claims a spaCy model for runs that
  parse nothing. **[breaking]**
- Unknown study parameters and unsupported feature types are refused at load time;
  `method:` on a Delta method is a deprecated alias for `variant:`. **[breaking]**
- **[results]** Zeta breaks ties alphabetically (scores equal to 12 decimals), so its word lists no
  longer change from run to run.
  Lists saved by earlier versions may contain other tied words; scores are unchanged.
- Zeta raises an error when only one of `group_a` / `group_b` is given (it was ignored) or when both
  are the same, and names an unknown group. **[breaking]**
- General Impostors and Rolling Delta refuse `target_ids` that are not in the corpus; a misspelt
  questioned document used to stay in the training set. **[breaking]**
- Stricter input checks. **[breaking]** `forensic.GeneralImpostors.verify` and
  `HierarchicalGroupComparison` refuse NaN or infinite features; Delta refuses a matrix without
  features; `CalibratedScorer.fit` needs at least 2 trials per class;
  `log_lr_from_probs_with_priors` needs `base > 1`; `forensic.metrics.ece` and `brier` refuse empty
  input and probabilities outside [0, 1]; `RollingDelta` refuses `step < 1`;
  `CategorizedCharNgramExtractor` takes `categories` only as a list or tuple.
- An unknown `scale` (e.g. `z-score`) or POS `tagset` is an error listing the allowed values; an
  unknown `scale` silently gave raw counts and an unknown `tagset` meant `fine`. `scale: null` is
  refused too; write `scale: none`. **[breaking]**
- New warnings: a known or impostor document with the same feature vector as the questioned one
  (`GeneralImpostors.verify`); `EderDelta` on features other than MFW; `hgbm` on training folds too
  small for any split; divergent transitions in `HierarchicalGroupComparison`, which also reports
  their number.
- **[results]** `expected_calibration_error` returns NaN when a probability is NaN, instead of
  skipping the affected bin.
- **[results]** Consensus trees quote document names in the Newick string when they contain spaces,
  commas, parentheses or similar characters. Ordinary names are unchanged.
- `lexical_diversity` features, and `readability` features with explicit `indices`, work with
  `classify` (they failed with "Cannot clone object"), and `n: [min, max]` works for `word_ngram`
  and `char_ngram`.
- The default German sentence-embedding model did not exist on the Hugging Face Hub; it is now
  `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`.
- The readability and function-word extractors accept a `language` such as `DE`. Changing
  `spacy_model` or `cache_dir` with `set_params` reloads the spaCy pipeline.
- `build_classifier` accepts `max_iter` for logreg and `probability` for the SVMs. The MDS reducer no
  longer passes `init` to scikit-learn before 1.8, which does not have it.
- Bootstrap consensus is about 8 to 17 times faster in our timings, cross-validation fits each fold
  once instead of twice, and MFW, lower-casing, MATTR and HD-D are faster. Results are identical.
- Cross-validation returns probabilities when `class_weight` is a dict of labels; they were silently
  missing. `indices` of the lexical-diversity and readability extractors must be a list or tuple.

### Command line and study runner

- `bitig run` refuses method ids that are not a plain folder name (e.g. `a/b`, `../x`), repeated
  feature or method ids, a study without `corpus.path` or without methods, and a `corpus.filter`
  that matches no documents. **[breaking]**
- `bitig run` warns about settings that have no effect (`cv` on methods other than classify,
  `cv.groups_from` without `kind: loao`, extra `features` entries, `features` or `group_by` on
  methods that ignore them) and about raw counts given to Delta, reduction or clustering, unless the
  method uses cosine distance.
- `kind: classify` names the unlabelled documents or the missing `group_by`, and a missing or unknown
  `features:` reference is explained.
- `result.json` has new keys: `document_ids` and `y_true` for delta, `document_ids` and `macro_f1` for
  classify. `provenance.feature_hash` is null for zeta, consensus, rolling_delta and verify, which
  never read the feature it described. `library_versions` also records umap-learn, numba, hdbscan,
  spacy-stanza and stanza when installed.
- Questioned documents no longer appear as an author called "None" in PCA and scatter legends (now
  "unlabelled") or in the Bayesian confusion matrix.
- Metadata TSVs saved with a byte-order mark (Excel, Notepad) load. A row with a blank label counts
  as a row, trailing tabs are ignored, a row with extra cells is reported with its line number, and
  `strict=False` logs the files without a row.
- A metadata TSV with a header but no rows fails strict loading, and `load_corpus` refuses files that
  would share a document id. **[breaking]**
- Common mistakes (bad paths, malformed YAML or metadata, invalid values, missing extras) print one
  `error:` line instead of a traceback; `BITIG_DEBUG=1` shows the traceback. Names, ids and paths
  that contain square brackets are printed as written.
- `bitig delta`, `bayesian`, `features`, `cluster` and `reduce` stop with an error when no features
  survive, instead of attributing every document to one author or writing an empty matrix. The Delta
  classes and `RollingDelta` refuse such a matrix too.
  `--mfw`, `--mfw-min`, `--n` and `--min-df` must be at least 1. **[breaking]**
- `bitig delta` and `bitig bayesian` exit 1 when `--test-filter` is malformed, matches no document or
  matches every document. Without the option they say that the matches are in-sample. **[breaking]**
- `delta`, `bayesian`, `classify` and `zeta` name a missing `--group-by` column or list the documents
  where it is blank. `bitig delta --method` also accepts `argamon_linear`, the `study.yaml` name.
- **[results]** `bitig features --type char_ngram` and `word_ngram` without `--n` use order 3 and 1
  (the default gave 1000-grams), and `--type function_word` applies an explicit `--scale`, which was
  ignored.
- `bitig features` rejects unknown `--scale` values, and `--scale` with `--type punctuation`.
  **[breaking]**
- **[results]** `bitig reduce` takes `--seed` (default 42), so MDS, t-SNE and UMAP coordinates are
  reproducible.
- **[results]** `bitig ingest --language` selects the language's default model and backend; it always
  loaded the English model. An explicit `--spacy-model` is always loaded by spaCy.
- A spaCy or Stanza model that is not installed gives an error naming the install command, in Python
  and in `bitig ingest`. This includes a Stanza model that cannot be downloaded for lack of a network.
- `bitig classify` prints precision, recall, F1 and support per class. `bitig cache` commands no
  longer create the directory they inspect.
- `bitig report` and `build_forensic_report` show result values and list failed methods. HTML reports
  embed their figures; Markdown reports link them relative to the output file, which defaults to
  `report.md` with `--format md`.
- `bitig report` exits 1 and writes nothing when the directory holds no `result.json`. **[breaking]**
- `bitig init` writes a loadable `study.yaml` for any project name, ignores `.bitig/` in git, and
  says that the default study needs `corpus/metadata.tsv`.
- `SpacyPipeline` names the documents that are too long for spaCy, and re-reading cached parses is
  faster. `run_study` restores the caller's matplotlib backend (matplotlib 3.10 or later).
- Figures: Zeta plots show one readable label per point; rolling Delta plots show the winning-author
  strip at full window width; dendrogram labels no longer overlap; interactive rolling Delta works
  with 14 or more documents; `plot_distance_heatmap` works without labels; consensus tree plots
  accept document ids that contain commas.

### Desktop GUI

- Results: "Interactive (plotly)" no longer crashes the page or needs the plotly.js CDN, the Bayesian
  posterior heatmap appears for saved runs, and there are per-document tables for nearest candidates
  (labelled uncalibrated), cluster labels, predictions and General Impostors scores.
- Run: a study whose methods failed is reported as failed, with the reason for each method, instead
  of "done."
- Forensic: the Unmasking accuracy curve is shown, and the corpus language can be chosen.
- Study and Ingest: Zeta and Consensus no longer build an unused feature, t-SNE has a perplexity
  field, Save writes the corpus shown on the page, and choosing another corpus folder replaces the
  auto-detected metadata file.
- Loading a corpus, General Impostors feature extraction and PDF export no longer freeze the window.
- `bitig gui --dev` and the `reload` argument of `bitig.gui.launch` are removed; the option never
  worked. **[breaking]**

### Dependencies and security

- `import bitig` no longer imports sentence-transformers at module load. With the
  `turkish` extra's torch < 2.6, transformers 5.20 failed on import with a `NameError`,
  which the `ImportError` guard did not catch, so `import bitig` itself crashed for
  `bitig[turkish,embeddings]` installs (weekly Turkish CI run of 2026-10-19).
- The `turkish` extra caps `transformers<5.19`: 5.19 needs torch >= 2.6 to build a model
  and 5.20 fails at import; 5.18 is the newest release that runs on torch 2.5.
- The `reports` extra requires `weasyprint>=70`, which fixes the advisories reported
  against 68.x.
- `pip-audit` over freshly resolved versions of all extras (October 2026) flags 2 packages, down from
  19: torch 2.5.1 and Stanza 1.6.1, which the `turkish` extra pins (spacy-stanza 1.0.4 caps
  stanza < 1.7, and stanza 1.6 does not load on torch >= 2.6). bitig does not ship a lockfile;
  upgrade existing environments to get the patched versions.
- Dependency floors match what works: `textstat>=0.7.9`, `typer>=0.15.4`, `pywebview>=6` (gui),
  `umap-learn>=0.5.9` and `hdbscan>=0.8.41` (cluster). `nltk`, which bitig imports, is declared.
  `scikit-learn` is capped below 1.11, which removes an option the SVM classifiers use.
- `questionary`, `joblib` and `pyphen` are no longer direct dependencies, and `bitig[viz]` no longer
  installs `ete3`; bitig used none of them.
- The source distribution includes the example `study.yaml` files, the changelog and `mkdocs.yml`, and
  no longer ships internal planning notes.
- CI: a manual publish tests the ref it publishes, actions are pinned to commits, and the weekly
  multi-language run covers the embedding extractors and `bitig ingest` with the German, Spanish and
  French models. Several tests that passed with the tested behaviour broken now fail, and seal
  verification, case input guards and every GUI page have new tests.

### Documentation

- New Forensic Lab page (EN/TR) documenting the case workflow, seals and `bitig case verify`.
- Tutorials corrected against real runs: Federalist (11 disputed papers, no projection step,
  measured PCA variance, uncalibrated Naive Bayes posteriors, byline caveat), Turkish (actual
  run outputs), PAN-CLEF (measured metrics; per-trial LR instead of a mean over trials).
- CLI and `study.yaml` references regenerated from the code; settings the runner ignores are
  marked. Getting-started, methods, features, topic-invariance and verification pages fixed.
- README and quickstart: PCA claims corrected and figure regenerated; stale status lines and
  test-count badge removed. `CITATION.cff` no longer claims feature parity with Stylo.
- [results] The Federalist example corpus no longer carries Project Gutenberg headers (number,
  title, venue/date and the author byline, which named Madison on every disputed paper). Only
  the essay body is analysed. With the leak gone, Burrows Delta at MFW 500 assigns No. 50 to the
  joint Hamilton–Madison class; every other reported attribution is unchanged (tutorial updated).
- Docs home page (EN/TR) rewritten on the README's model; concepts, forensic (calibration,
  evaluation, reporting), tutorials index, API reference and getting-started pages checked
  against the code (nonexistent `CalibratedScorer` methods, AUC range, Tippett output, English
  readability indices, run-directory figures, provenance fields, two-sided verbal scale).
  `mkdocs.yml` "edit this page" links now point at `docs/site/`.
- [results] The Turkish example study no longer includes Burrows Delta, which failed on its
  single-author corpus.
- Install pages and README: the `*_trf` spaCy models need `torch<2.16`, because they use
  `torch.jit.script`, which torch 2.16 removed.
- Documentation corrected on: which routes use Stanza for Turkish (and the IMST treebank its default
  model uses), how to combine feature matrices, what `ZetaEder` computes, whole-document proportions
  in Zeta, truncation of long documents by the embedding extractors, and `preprocess.spacy`, which
  `bitig run` does not read. The Python API reference lists every class and function `bitig` exports.
- README images and links work on the PyPI page. The translators' glossary is no longer published.

## 0.3.1 (2026-06-08)

- Made the `bitig[turkish]` extra resolvable (Stanza / spacy-stanza / torch version pins).

## 0.3.0 (2026-06-07)

Forensic-methodology and robustness pass driven by an external audit
(`design/audit-2026-06-03.md`).

- Added the two-sided ENFSI/Nordgaard verbal scale for likelihood-ratio reporting,
  centralised in `bitig.forensic.verbal_scale`.
- Chain-of-custody seal hardening for case signing and verification.
- Corrected four stylometry methods and several forensic details (General Impostors
  fidelity, Delta resubstitution labelling, c@1).
- Path-traversal hardening and atomic writes for the Forensic Lab case store.
- Packaging: split out the `cluster` extra (UMAP, HDBSCAN); metadata and typing sweep.
- GitHub Actions Trusted Publishing workflow for PyPI releases.
- Added a CI job for the GUI, report and PDF tests. Its pytest step did not run until the
  2026-09-26 audit remediation, because the job's mypy step failed first.

## 0.2.0 (2026-05-17, tagged; not published to PyPI)

- Forensic Lab case workflow (`bitig case new/list/open/status/fork/sign/verify`).
- Plotly interactive renderers (rolling Delta, impostors, reliability diagram) and a
  static/interactive toggle on the GUI Results page.

## 0.1.1 (2026-05-04)

- Package renamed from `tamga` to `bitig`.
- NiceGUI desktop GUI, with General Impostors and rolling Delta pages.
- Plotly renderers for the core figures (dendrogram, scatter, distance heatmap, confusion
  matrix, PCA biplot, posterior heatmap); matplotlib PCA biplot, posterior heatmap,
  reliability diagram, bootstrap consensus tree, rolling Delta and impostors plots.

## 0.1.0 (2026-04-23)

First release. The `v0.1.0` tag holds the package under its original name, `tamga`.

- Corpus and features: `.txt` + TSV ingestion; MFW, character / word / POS n-grams,
  dependency bigrams, function words, punctuation, readability, sentence length, lexical
  diversity and optional sentence / contextual embeddings.
- Methods: Burrows, Eder, Argamon, Cosine and Quadratic Delta; classic and Eder Zeta; PCA,
  MDS, t-SNE, UMAP; Ward, k-means, HDBSCAN; bootstrap consensus trees; sklearn
  classification with stylometry-aware CV; Bayesian Wallace–Mosteller and hierarchical group
  comparison.
- Forensic toolkit: General Impostors, Unmasking, Sapkota character n-gram categories,
  Stamatatos distortion, Platt / isotonic calibration, LR and PAN evaluation metrics,
  chain-of-custody provenance and an LR-framed HTML report template.
- Languages: English, Turkish, German, Spanish and French behind the `languages` registry,
  with native readability formulas and Turkish parsing through Stanza.
- Orchestration: the declarative `study.yaml` runner (`run`), the Rich-based `shell`,
  matplotlib figures and `Result` records (JSON, Parquet, figures).
- Documentation: MkDocs Material site (EN and TR) with Federalist, PAN-CLEF and Turkish
  tutorials.
