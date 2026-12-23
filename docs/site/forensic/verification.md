# Verification

Authorship *verification* is a one-class decision: **did this specific candidate produce
this questioned document?** Real case-work rarely offers a closed candidate set, so
verification — not attribution — is the forensically canonical task.

bitig ships two complementary verifiers.

## General Impostors

*Use when:* you have one questioned document, one candidate's known documents, and a
pool of ~100+ impostor documents from other authors — the forensically canonical
same-author-or-not question with a closed candidate.
*Don't use when:* you have no impostor pool available, or your candidate's known
writings are less than ~1000 words total (the test becomes sample-size-bound).
*Expect:* a score in `[0, 1]`; calibrate with `CalibratedScorer` before reporting as
an LR.

Koppel & Winter (2014). For a questioned document Q, a candidate's known documents K,
and a pool of impostor documents I drawn from other authors, repeatedly:

1. Sample a random feature subspace.
2. Sample m impostors from the pool.
3. Check whether Q is closer to K than to any sampled impostor.

The fraction of winning iterations is the verification score in [0, 1]. Q must beat
all m sampled impostors, so with no authorship signal it wins about `1/(1+m)` of the
time: that chance level, not 0.5, is the baseline to read a score against.

With several known documents, each iteration compares Q with one of them, drawn at random
(`aggregate="single"`). Impostors are single documents too, so the number of known documents
does not decide the score. In a simulation without author differences (400 trials, 1500-word
texts, 16 impostor documents, 4 per iteration, chance 0.20), the mean score was 0.20–0.21
with one, two, four and eight known documents, for cosine on z-scores, cosine on relative
frequencies and minmax.

`"centroid"` compares Q with the mean of the known documents instead. A mean is less noisy
than a single document, so the score moves away from chance whoever wrote Q: in the same
simulation four known documents gave 0.06, 0.84 and 0.94. `"nearest"` takes the most similar
known document and pushes the score up. With several known documents both give a
`UserWarning`, and the result has no `chance`.

The same comparison on 1500-word excerpts from English novels (61 authors, 300 trials per
cell, four known documents, 16 impostor documents by 16 authors, 500 most frequent words).
Each cell gives the mean score, then the share of trials that score 0.6 or more
(halfway between chance and 1):

| Similarity | Q by | `"single"` | `"centroid"` |
|---|---|---|---|
| cosine on z-scores | another author | 0.16, 0 % | 0.05, 1 % |
| | the candidate | 0.41, 18 % | 0.40, 28 % |
| cosine on relative frequencies | another author | 0.21, 1 % | 0.53, 41 % |
| | the candidate | 0.34, 11 % | 0.70, 67 % |
| minmax on relative frequencies | another author | 0.19, 2 % | 0.62, 56 % |
| | the candidate | 0.39, 17 % | 0.83, 82 % |

Four limits remain:

- Scores become less extreme as known documents are added, because each score averages over
  them. In the z-score setting above, the share of true authors at 0.6 or more fell from 37 %
  with one known document to 9 % with eight, although the score separated the two groups
  better (AUC 0.76 and 0.89). Do not use one fixed cut-off for different numbers of known
  documents: calibrate on trials with the same number and the same settings as the case.
- With z-scored features and `cosine`, the known documents pull the origin of the z-scores
  towards the candidate. Texts by other authors then score somewhat below chance: 0.20, 0.18,
  0.16 and 0.13 with one, two, four and eight known documents in the z-score setting above.
- Chance assumes impostors that resemble Q as much as the candidate does. With only the five
  Federalist papers by Jay as impostors and one known paper, Q papers by the wrong one of
  Hamilton and Madison scored 0.83–0.89 on average against a chance of 0.25. Several impostor
  documents by the same author also raise the score: with 16 excerpts by only four authors
  (French, German and Spanish novels) and one known document, texts by another author scored
  0.23–0.28 against a chance of 0.20. Use many impostor authors who write in the same genre.
- Chance also assumes that the known and the impostor documents are about equally long. A longer
  text gives less noisy frequencies, so on relative frequencies longer known documents push
  the score up whoever wrote Q, and shorter ones push it down. Cosine on z-scores is also
  affected, and the direction depends on the features: with all character 3-grams, longer known
  documents push the score down, also for the true author. With only the 2000 or the 500 most
  frequent 3-grams and one known document, they push it up
  ([table](#on-the-gui-forensic-page)). Cut the known and impostor texts into excerpts of the same
  length. The length of Q did not shift the mean score of unrelated texts in the simulation or
  the novels (500 and 5000 words, others 1500).

Mean score of texts by another author when the known document has a different length from the
impostor documents and Q (1500 words each; one known document, 16 impostor documents, 500 most
frequent words, chance 0.20). The simulation has no author differences (150 trials per cell); the
novels are the English ones above (200 trials):

| Known document | Data | cosine on z-scores | cosine on relative frequencies | minmax on relative frequencies |
|---|---|---|---|---|
| 500 words | simulation | 0.10 | 0.00 | 0.00 |
| | novels | 0.14 | 0.08 | 0.02 |
| 1500 words | simulation | 0.21 | 0.21 | 0.21 |
| | novels | 0.19 | 0.21 | 0.20 |
| 5000 words | simulation | 0.30 | 0.79 | 0.90 |
| | novels | 0.19 | 0.37 | 0.42 |

With all character 3-grams on the same novels (80 trials), a known document of 5000 instead of 1500
words changed these means from 0.26 to 0.12, from 0.22 to 0.64 and from 0.22 to 0.77. Cosine on
raw counts gives the same scores as cosine on relative frequencies.

```python
from bitig.features import MFWExtractor
from bitig.forensic import GeneralImpostors

# Build features over the pooled corpus so Q, K, and impostors share one vocabulary.
fm = MFWExtractor(n=200, scale="zscore", lowercase=True).fit_transform(pooled_corpus)
# slice_by_ids is not part of bitig: write a small helper that returns a FeatureMatrix
# with the chosen rows (see slice_fm in the PAN-CLEF tutorial).
q_fm      = slice_by_ids(fm, ["questioned"])
known_fm  = slice_by_ids(fm, known_doc_ids)
impostors = slice_by_ids(fm, impostor_doc_ids)

gi = GeneralImpostors(n_iterations=100, feature_subsample_rate=0.5, seed=42)
result = gi.verify(questioned=q_fm, known=known_fm, impostors=impostors)
result.values["score"]       # in [0, 1]
result.values["chance"]      # 1 / (1 + m), the average score without an authorship signal (see the limits above)
result.values["wins"]        # raw winning-iteration count
```

`verify` raises `ValueError` when a feature matrix holds NaN or infinite values. It gives a
`UserWarning` when a known or impostor document has the same feature vector as Q: if they are
the same text, the score is meaningless.

### Knobs

| Parameter | Default | Purpose |
|---|---|---|
| `n_iterations` | 100 | Number of random subspace + impostor-sample iterations |
| `feature_subsample_rate` | 0.5 | Fraction of features sampled per iteration |
| `impostor_sample_size` | `ceil(sqrt(pool_size))` | Impostors per iteration — scales sub-linearly so large pools don't trivialise the test |
| `similarity` | `"cosine"` | `"cosine"` (real-valued) or `"minmax"` (non-negative features only) |
| `aggregate` | `"single"` | With several known documents: `"single"` (one drawn at random per iteration), `"centroid"` (their mean) or `"nearest"` (the most similar one). The last two shift the score with the number of known documents and give a `UserWarning` |
| `seed` | 42 | RNG seed (feature, impostor and known-document sampling) |

### On the GUI Forensic page

The page offers two feature sets for General Impostors: all character 3-grams (the default) and
the 500 most frequent words. Both are z-scored relative frequencies, compared with cosine. The
z-scores are computed over Q, the known texts and the impostor texts together.

The table compares raw counts and z-scores of character 3-grams, computed with the page's own
functions. Q and the impostor texts have 1500 words. Each cell gives the mean score of texts by
another author, the mean score of texts by the candidate, and the AUC. English novels: 200 trials
of each kind (150 with 5000-word known texts), one impostor text per author. French, German and
Spanish novels: 200 trials, 16 impostor texts by four authors.

| Novels | Known texts × words | Impostor texts | Chance | Raw counts | z-scores |
|---|---|---|---|---|---|
| English | 1 × 1500 | 16 | 0.20 | 0.19 / 0.41 / 0.68 | 0.22 / 0.56 / 0.78 |
| English | 4 × 1500 | 16 | 0.20 | 0.20 / 0.43 / 0.79 | 0.15 / 0.49 / 0.87 |
| English | 1 × 1500 | 5 | 0.25 | 0.25 / 0.46 / 0.67 | 0.29 / 0.58 / 0.73 |
| English | 4 × 1500 | 5 | 0.25 | 0.26 / 0.48 / 0.72 | 0.16 / 0.43 / 0.78 |
| English | 1 × 5000 | 16 | 0.20 | 0.61 / 0.80 / 0.69 | 0.14 / 0.46 / 0.80 |
| English | 4 × 5000 | 16 | 0.20 | 0.59 / 0.84 / 0.80 | 0.05 / 0.34 / 0.90 |
| English | 4 × 5000 | 5 | 0.25 | 0.67 / 0.86 / 0.74 | 0.02 / 0.11 / 0.74 |
| French, German, Spanish | 1 × 1500 | 16 | 0.20 | 0.18 / 0.48 / 0.75 | 0.28 / 0.73 / 0.85 |
| French, German, Spanish | 4 × 1500 | 16 | 0.20 | 0.20 / 0.50 / 0.82 | 0.19 / 0.64 / 0.91 |

z-scores separate the authors better or equally well in every row. Two points need care:

- With all character 3-grams as z-scores, longer known texts lower every score. With four known
  texts of 5000 words and only five impostor texts, true authors scored 0.11 on average, below
  chance. A low score is then no evidence against the candidate. The page shows the median lengths
  of the known and impostor texts: cut both into excerpts of the same length.
- With one known text, unrelated texts scored slightly above chance (0.28 against 0.20 for the
  French, German and Spanish novels). With several known texts they scored below it.

The effect of longer known texts depends on the features. The next table shows how the mean scores
change when the known texts have 5000 instead of 1500 words (150 trials of each kind, z-scores).
Each cell gives texts by another author / texts by the candidate. The page does not offer the 2000
most frequent 3-grams; in the API they are `CharNgramExtractor(n=3, scale="zscore",
max_features=2000)`. The 500 most frequent 3-grams behave like them.

| Novels | Known texts | Impostor texts | All 3-grams | 2000 most frequent 3-grams | 500 most frequent words |
|---|---|---|---|---|---|
| English | 1 | 16 | 0.23 → 0.14 / 0.56 → 0.46 | 0.22 → 0.30 / 0.55 → 0.71 | 0.22 → 0.23 / 0.48 → 0.58 |
| English | 1 | 5 | 0.29 → 0.06 / 0.60 → 0.31 | 0.29 → 0.43 / 0.59 → 0.79 | 0.28 → 0.28 / 0.55 → 0.62 |
| English | 4 | 16 | 0.16 → 0.05 / 0.49 → 0.34 | 0.15 → 0.15 / 0.48 → 0.60 | 0.15 → 0.12 / 0.42 → 0.49 |
| English | 4 | 5 | 0.17 → 0.02 / 0.41 → 0.11 | 0.14 → 0.15 / 0.37 → 0.42 | 0.15 → 0.10 / 0.34 → 0.30 |
| French, German, Spanish | 1 | 16 | 0.28 → 0.20 / 0.75 → 0.67 | 0.29 → 0.41 / 0.74 → 0.86 | 0.26 → 0.30 / 0.65 → 0.74 |
| French, German, Spanish | 4 | 16 | 0.19 → 0.09 / 0.65 → 0.48 | 0.19 → 0.23 / 0.64 → 0.75 | 0.20 → 0.17 / 0.55 → 0.60 |

With the 500 most frequent words, longer known texts changed the scores of other authors' texts by
at most 0.05. With one known text and only the most frequent 3-grams, those scores rose clearly
above chance: a high score is then no evidence for the candidate.

### Ties

Ties break **toward the impostors**, in both implementations below. If Q is equally close to K
and an impostor, the iteration counts as a loss — the forensically conservative choice. Values
that differ by no more than about `1e-12` count as equal, so that rounding does not decide. Ties
occur when the same text is filed under the candidate and under an impostor.

### Two implementations

`bitig.forensic.GeneralImpostors` (this page) compares Q with individual impostor
**documents** in feature matrices you build. `bitig.methods.imposters.GeneralImposters`,
used by `bitig run` (`kind: verify`) and Forensic Lab Cases, fits its own MFW space and
compares Q with author **centroids**. Both sample `ceil(sqrt(pool))` impostors per
iteration by default and return an uncalibrated win fraction in [0, 1] — read it against
its chance level, never as a likelihood ratio. Both report `chance` (= `1/(1+m)`). Only the
corpus-level variant has a `verified` flag; its `threshold` defaults to halfway between
chance and 1 and must exceed chance (a lower value raises `ValueError`). Their scores
differ; a parity test checks they reach the same verdict on unambiguous cases.

In the corpus-level variant every centroid of an iteration is built from the same number of
documents. When authors have unequal numbers of training documents, each iteration draws, for
the candidate and every sampled impostor, the smallest number any of them has, and measures
`cosine` from the mean of the drawn documents. The variant
then gives a `UserWarning` and adds two values to the result:
`training_documents_per_author` (the counts) and `documents_drawn_per_author` (`min` and
`max` over the iterations, because the number depends on which impostors were sampled).
The documents left out cost power, above all when one author has a single document. On
1500-word excerpts from French, German and Spanish novels with four impostor authors and
`burrows`, the true author was verified in 143 of 240 trials with four documents per author,
and in 39 of 240 with eight documents for the candidate and one per impostor. Give every
author several documents.

`chance` is the average for unrelated texts, not a limit. The iterations reuse the same few
documents, so single scores vary widely: with four documents per author, the default
threshold verified 8–18 % of unrelated authors, on these novels and on synthetic texts
without author differences (`burrows` and `cosine`). Read `verified` as a screening aid, not
as a test at the 5 % level.

The corpus-level variant raises `ValueError` for `target_ids` that are not in the corpus.

## Unmasking

*Use when:* you have two long texts (at least 5,000 words each, better 10,000 or more) and
known same-author and different-author pairs of similar genre and length to compare with.
*Don't use when:* either text is short, or you have no comparison pairs. If you have texts by
other authors, start with a method that uses them and take Unmasking as a second opinion.
*Expect:* `accuracy_mean`, the mean accuracy with which chunks of the two texts are told apart
while the most telling features are removed. **Low means more same-author-like.** It is not a
verdict, and bitig ships no threshold for it.

Koppel & Schler (2004), in the version of Koppel, Schler & Bonchek-Dokow (2007). The questioned
text Q and the known text K are cut into chunks of 500 words. Then:

1. **Balance.** If one side has more chunks, a random surplus is discarded, so that both sides
   have the same number. This is done 5 times and the results are averaged.
2. **Train and measure in cross-validation folds.** In each fold, a linear SVM learns to tell Q
   chunks from K chunks, and its accuracy is measured on the held-out chunks.
3. **Remove** the 3 features that point most strongly to Q and the 3 that point most strongly
   to K, according to the SVM of that fold, which was trained without the held-out chunks.
   Repeat steps 2 and 3 for 10 rounds.

The word list and its scaling are built once per draw on all its chunks, without using the
labels Q and K.

The curve has 11 points: one before any removal and one after each round. Guessing gives about
50 %, whatever the lengths of the two texts.

```python
from bitig.features import MFWExtractor
from bitig.forensic import Unmasking

result = Unmasking(seed=42).verify(
    questioned=questioned_text,            # str, Document, or Corpus
    known=known_text,
    extractor=MFWExtractor(n=250, scale="zscore", lowercase=True),
)
result.values["accuracy_mean"]     # the main score: low = more same-author-like
result.values["accuracy_curve"]    # list[float], length n_rounds + 1
result.values["warnings"]          # list[str], empty if there are none
```

### Reading the result

| Value | Meaning |
|---|---|
| `accuracy_mean` | Mean of the curve. Compare it with the same number for known pairs. |
| `accuracy_curve` | Cross-validated accuracy before removal and after each round. |
| `accuracy_initial`, `accuracy_final`, `accuracy_drop` | First point, last point and their difference. The drop is descriptive only: a large drop does not mean same author. |
| `curve_sd_over_resamples` | How much each point of the curve varied over the 5 balanced draws. |
| `n_rounds_measured` | Rounds with a measured accuracy. If the features run out, the curve stops there. |
| `n_q_words`, `n_k_words`, `n_q_chunks`, `n_k_chunks`, `n_chunks_used_per_side` | Size of both sides, and the number of chunks each side contributed to a draw. |
| `elimination_counts` | For each round, in how many of the fold models (10 folds × 5 draws) each feature was removed. |
| `warnings` | Warnings about length, short documents or features that ran out. |

Do not expect same-author texts to fall to 50 %. In a test on English novels (below), the average
curve for two books by one author went from 98 % to 86 % at 10,000 words per side, and for two
authors from 100 % to 95 %. Only 1 % of the same-author pairs reached 60 % in any round.

### How long the texts must be

The rule applies to the shorter side.

| Shorter side | What `verify` does |
|---|---|
| under 5,000 words | Raises `ValueError`. `allow_short=True` runs it anyway and records this in the result. |
| 5,000 to 9,999 words | Runs with a `UserWarning`, also stored in `warnings`: exploratory only. |
| 10,000 words or more | Runs without a warning. |

The 5,000 line is a judgement, not a sharp break: 3,000 and 5,000 words did about equally well.
The numbers come from a test on 31 authors of English novels, with 93 pairs of books by the
same author and 186 pairs by different authors. AUC is the chance that a same-author pair gets
the lower score: 0.5 is guessing, 1 is perfect. Brackets are 95 % intervals.

| Words per side | AUC of `accuracy_mean` | AUC of `accuracy_drop` |
|---|---|---|
| 1,500 / 1,500 | 0.68 (0.61–0.76) | 0.56 |
| 3,000 / 3,000 | 0.74 (0.65–0.83) | 0.66 |
| 5,000 / 5,000 | 0.73 (0.65–0.80) | 0.69 |
| 10,000 / 10,000 | 0.83 (0.78–0.89) | 0.79 |
| 20,000 / 20,000 | 0.90 (0.85–0.94) | 0.86 |
| 3,000 / 30,000 | 0.79 (0.72–0.86) | 0.64 |
| 5,000 / 50,000 | 0.82 (0.75–0.89) | 0.74 |
| 10,000 / 50,000 | 0.92 (0.87–0.96) | 0.88 |

With a cut-off set on novels by other authors at the same length, the average of the two error
rates was 32 % at 5,000 words per side, 27 % at 10,000 and 18 % at 20,000. On the same pairs,
cosine Delta with other novels as a reference corpus had a higher AUC at every length (0.87 at
5,000 words per side, 0.91 at 10,000, 0.93 at 20,000). General Impostors was not compared.

### Comparison pairs

A cut-off does not carry over from one genre to another. The cut-offs learned on novels called
82 % of 105 Hamilton/Madison pairs of about 4,000 words, and 89 % of 36 pairs of about 8,000
words, "same author". To read a score:

1. Collect texts of the genre, period and length of your case, by several authors with at least
   two texts each. Cut them to the lengths of Q and K.
2. Run `verify` with the same settings and extractor on same-author pairs and on
   different-author pairs.
3. See where the score of your case falls among them, or turn it into a likelihood ratio with
   [`CalibratedScorer`](calibration.md#calibratedscorer). Pass `1 - accuracy_mean`, so that
   higher means more same-author-like.

```python
from bitig.forensic import CalibratedScorer

scores = [1 - r.values["accuracy_mean"] for r in comparison_results]
scorer = CalibratedScorer(method="platt").fit(scores, labels)   # 1 = same author, 0 = different
scorer.predict_log_lr([1 - result.values["accuracy_mean"]])
```

### Settings

| Parameter | Default | Purpose |
|---|---|---|
| `chunk_size` | 500 | Words per chunk. 250 is an option; use one value for the case and its comparison pairs. |
| `n_rounds` | 10 | Elimination rounds |
| `n_eliminate` | 3 | Features removed per side in each round |
| `n_folds` | 10 | Cross-validation folds; lowered to the number of chunks per side if that is smaller |
| `n_resamples` | 5 | Balanced draws that are averaged |
| `min_chunks_per_class` | 3 | Minimum chunks on each side |
| `allow_short` | `False` | Run with fewer than 5,000 words on the shorter side |
| `seed` | 42 | Seed of the draws and folds |

Use 250 features, as published, and an extractor that scales them, such as `scale="zscore"`.
With thousands of features, removing six per round changes little. The extractor you pass is
copied and fitted on each draw; it is not changed itself. In a `Corpus`, every document is
chunked separately, so a document shorter than `chunk_size` becomes one short chunk. Short chunks
tend to lower the score, which looks like "same author", and `verify` warns about them. For 15
same-author and 15 different-author pairs of novels at 10,000 words per side, the average scores
were 0.92 and 0.98 with each side as one text, but 0.81 and 0.88 with each side cut into 100
documents of 100 words. Join short texts into one document first.

Results from bitig versions with `eliminated_per_round` in their values come from an earlier
procedure. They have no `procedure` parameter (now `"ks2007"`), and their numbers must not be
compared or calibrated together with new ones.

Language-dependent extractors such as `FunctionWordExtractor` use the language of the `Corpus`
inputs. Two corpora of different languages raise `ValueError`. Plain strings and `Document`
objects carry no language; if neither input is a `Corpus`, English is used. For texts in
another language, pass `Corpus(documents=[...], language="tr")`.

### When to pick which

| Situation | Pick |
|---|---|
| Either text under 5,000 words | `GeneralImpostors`. Unmasking refuses such texts by default. |
| Texts by other authors are available | A method that uses them. For texts of 10,000 words or more, add Unmasking as a second opinion. |
| Two long texts and no impostor pool | `Unmasking`, read against known pairs of the same genre and length. |
| Building an evidential report | Calibrate each method with `CalibratedScorer`. Report each method's result; do not average their scores. |

## Reference

::: bitig.forensic.verify.GeneralImpostors
    options:
      show_root_full_path: false

::: bitig.forensic.unmasking.Unmasking
    options:
      show_root_full_path: false
