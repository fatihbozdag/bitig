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
  the score up whoever wrote Q, and shorter ones push it down. Cosine on z-scores shifts less,
  and not always in that direction. Cut the known and impostor texts into excerpts of the same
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

With character 3-grams on the same novels (80 trials), a known document of 5000 instead of 1500
words changed these means from 0.26 to 0.12, from 0.22 to 0.64 and from 0.22 to 0.77. Cosine on
raw counts, the default of the Forensic page in the GUI, gives the same scores as cosine on
relative frequencies: with 5000 words, 64 % of the texts by another author scored 0.6 or more.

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

### Ties

Ties break **toward the impostors** (strict `>`). If Q is equally close to K and an
impostor, the iteration counts as a loss — the forensically conservative choice.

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

*Use when:* you have long same-author prose candidates (novel chapters, long essays,
blog archives) and want a distribution-free verification — the accuracy-drop curve
itself is interpretable evidence.
*Don't use when:* your documents are short (<~1500 words per side) — Unmasking needs
enough chunks to run cross-validation meaningfully.
*Expect:* an accuracy curve across elimination rounds; same-author pairs show a steep
drop, different-author pairs stay high (small drop).

Koppel & Schler (2004). A distribution-free, long-text verification method. Chunk Q
and K into word-windows, then iteratively:

1. Train a binary classifier to distinguish Q-chunks from K-chunks.
2. Measure CV accuracy.
3. Remove the **top-N most-Q-discriminating** and **top-N most-K-discriminating**
   features (2 × N per round per Koppel & Schler).
4. Repeat.

Same-author documents are stylistically similar: once a few surface differences are
removed, the classifier collapses quickly (large drop). Different-author documents keep
yielding discriminating features, so accuracy stays high (small drop).

```python
from bitig.features import MFWExtractor
from bitig.forensic import Unmasking

unmasking = Unmasking(chunk_size=500, n_rounds=10, n_eliminate=3, seed=42)
result = unmasking.verify(
    questioned=questioned_text,            # str, Document, or Corpus
    known=known_text,
    extractor=MFWExtractor(n=200, scale="zscore", lowercase=True),
)
result.values["accuracy_curve"]    # list[float], length n_rounds
result.values["accuracy_drop"]     # scalar summary (curve[0] - curve[-1])
result.values["eliminated_per_round"]   # auditable per-round feature removal
```

Language-dependent extractors such as `FunctionWordExtractor` use the language of the `Corpus`
inputs. Two corpora of different languages raise `ValueError`. Plain strings and `Document`
objects carry no language; if neither input is a `Corpus`, English is used. For texts in
another language, pass `Corpus(documents=[...], language="tr")`.

### When to pick which

| Situation | Pick |
|---|---|
| Short CMC / threat texts (< ~2000 words total) | `GeneralImpostors`. Unmasking needs more text per side to run CV meaningfully. |
| Long prose (novels, essays, blog archives) | `Unmasking` — the accuracy-drop curve is directly interpretable. Pair with GI as a second opinion. |
| Building an evidential report | Run both, calibrate both with `CalibratedScorer`. Report each method's result; do not average their scores. |

## Reference

::: bitig.forensic.verify.GeneralImpostors
    options:
      show_root_full_path: false

::: bitig.forensic.unmasking.Unmasking
    options:
      show_root_full_path: false
