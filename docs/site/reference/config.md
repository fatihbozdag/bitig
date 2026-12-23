# study.yaml schema

The declarative study config consumed by `bitig run`. A minimal example:

```yaml
name: my-study
seed: 42

corpus:
  path: corpus
  metadata: corpus/metadata.tsv

features:
  - id: mfw200
    type: mfw
    n: 200
    scale: zscore
    lowercase: true

methods:
  - id: burrows
    kind: delta
    variant: burrows
    features: mfw200
    group_by: author
```

The file is validated in two passes. Loading checks its shape: every section rejects keys it
does not know, so a misspelt top-level or section key is an error. `bitig run` then checks
every feature and method parameter against the constructor it is passed to and refuses the
study if any is unknown, so a typo or a stale key fails at load time instead of being
silently ignored. Known settings that have no effect on a method only raise a warning; they are
listed under [methods](#methods).

!!! note "Accepted but currently not used"
    Some sections are part of the schema (so a `study.yaml` that sets them loads) but
    `bitig run` does not read them yet: **`viz`**, **`report`**, **`cache`**,
    **`preprocess.spacy`** (`model`, `backend`, `device`, `exclude`) and
    **`preprocess.normalize`**. They are marked below. Setting them has no effect on a run.

## Top-level keys

| Key | Type | Required | Description |
|---|---|---|---|
| `name` | str | no | Study name (default `unnamed-study`); recorded in `resolved_config.json` |
| `seed` | int | no | Default seed (42). Passed to every stochastic method unless it sets its own (see [reproducibility](../concepts/results.md)). |
| `corpus` | object | yes | Corpus config (below) |
| `preprocess` | object | no | Corpus language; spaCy and normalisation settings (below) |
| `features` | list | no | Feature extractors referenced by methods (default: none) |
| `methods` | list | no | Methods to run (default: none; `bitig run` needs at least one) |
| `output` | object | no | Output directory / timestamping |
| `viz` | object | no | *Accepted but currently not used* |
| `report` | object | no | *Accepted but currently not used* |
| `cache` | object | no | *Accepted but currently not used* |

## corpus

```yaml
corpus:
  path: corpus                    # directory of .txt files
  metadata: corpus/metadata.tsv   # optional TSV with filename + arbitrary fields
  filter:                         # optional: subset the corpus before running
    role: [train]
```

| Key | Description |
|---|---|
| `path` | Directory of `.txt` files (required; an empty value is refused, write `.` for the current directory). |
| `metadata` | Optional TSV with a `filename` column plus any fields. When given, every text file must have a row — there is no `strict` switch in `study.yaml`. A row with blank cells counts as a row; a row with more cells than the header is an error. A byte-order mark is accepted. |
| `filter` | Keep only documents whose metadata matches every key: a scalar value is an exact match, a list is membership. TSV values are text, so quote numbers (`year: '1788'`). A filter that matches no documents is an error. |

## preprocess

```yaml
preprocess:
  language: en              # en, tr, de, es, fr
```

| Key | Description |
|---|---|
| `language` | Corpus language code (default `en`; case-insensitive). Selects function-word lists, readability formulas and similar language-specific resources. |
| `spacy.model`, `spacy.backend` (`spacy` \| `spacy_stanza`), `spacy.device` (`auto` \| `cpu` \| `mps` \| `cuda`), `spacy.exclude` | *Accepted but currently not used.* `bitig run` does no spaCy parsing; the extractors it supports work on raw text. To choose a spaCy model for `bitig ingest`, use its `--spacy-model` option. |
| `normalize.lowercase`, `normalize.strip_punct`, `normalize.collapse_numerals`, `normalize.expand_contractions` | *Accepted but currently not used.* Lower-casing is set per feature (`lowercase:`). |

## features

Each feature extractor is a dict with an `id` (referenced by methods), a `type`, and
type-specific params, written either inline or under a `params:` key. Feature ids must be unique.

### Supported types

| type | params |
|---|---|
| `mfw` | `n`, `min_df`, `max_df`, `scale` ({none, zscore, l1, l2}), `lowercase` |
| `word_ngram` | `n` (int or [min, max]), `lowercase`, `scale`, `max_features` |
| `char_ngram` | `n` (int or [min, max]), `include_boundaries`, `scale`, `max_features` |
| `function_word` | `wordlist` (optional list; [replaces the bundled one](../concepts/features.md#functionwordextractor)), `language`, `scale` |
| `punctuation` | (none); counts [ASCII marks only](../concepts/features.md#punctuationextractor) |
| `lexical_diversity` | `indices` (default `[ttr, yules_k]`) |
| `readability` | `indices`, `language` |

The schema also knows `pos_ngram`, `dependency_bigram`, `sentence_length`,
`sentence_embedding` and `contextual_embedding`, but `bitig run` does not implement them and
refuses a study that uses them. They are available from the Python API.

`scale` defaults to `zscore` for `mfw` and to `none` (raw counts) for `word_ngram`, `char_ngram`
and `function_word`; `punctuation` always gives raw counts. `bitig run` warns when a `delta`,
`reduce` or `cluster` method gets raw counts, because text length then dominates the distances.

`lowercase` defaults to `false` for `mfw` and `word_ngram`, so a hand-written study that omits it
counts "The" and "the" separately. Studies from `bitig init` and the GUI, and new Forensic Lab
cases, write `lowercase: true`, and the command-line methods always fold case. For `verify` and
`rolling_delta`, which build their own word list, `lowercase` defaults to `true`.

The vocabulary and z-scores of a feature are fitted on every document left after `corpus.filter`,
including unlabelled (questioned) ones. `bitig delta` and `bitig bayesian` with `--test-filter`
fit them on the training documents only, so their results can differ from a study's. `classify`
refits the feature inside each training fold.

The difference matters when there are few known texts. In 300 trials on the Federalist papers (2 to 4
known papers per author, one questioned paper, 500 words, `lowercase: true`) the two ways named
different authors in 8% of the trials with `burrows` and 9% with `cosine`. Neither way was better
throughout:

| Share of correct attributions | Questioned text included (`bitig run`, Cases) | Known texts only (`bitig delta --test-filter`) |
|---|---|---|
| `burrows` | 0.690 | 0.717 |
| `cosine` | 0.893 | 0.840 |

On a small set, run both with the same settings (for these, `bitig delta --mfw 500 --mfw-min 1`) and
report a disagreement.

## methods

Each method is a dict with an `id`, a `kind`, an optional `features` (feature id), an
optional `group_by` (metadata column), an optional `cv` block (classify only), plus params —
written inline or under a `params:` key. The id names the folder the method writes to: it must be
unique and a plain folder name (no `/` or `\`, not `.`, `..` or `resolved_config.json`). When
`features` is a list only its first entry is used. `zeta`, `consensus`, `rolling_delta` and
`verify` work on the corpus directly and do not use `features`.

`bitig run` warns when `features` lists more than one entry, when `features` is set on `zeta`,
`consensus`, `rolling_delta` or `verify`, when `group_by` is set on `cluster` or `consensus`, when
`cv` is set on anything but `classify`, and when `cv.groups_from` is set without `kind: loao`.

### Supported kinds

| kind | Description |
|---|---|
| `delta` | Nearest-centroid attribution; needs `features` and `group_by`. `variant:` is one of `burrows` (default), `cosine`, `eder`, `eder_simple`, `argamon_linear`, `quadratic`. `method:` is a deprecated alias for `variant:`. |
| `zeta` | Craig's Zeta; needs `group_by`. Counts whole documents, so [cut texts of unequal length](../concepts/methods.md#contrast-zeta) first. Params: `variant` (`classic` default, `eder`), `top_k` (default 20), `min_df`, `group_a`, `group_b` (both or neither; default: the two largest groups). |
| `reduce` | Dimensionality reduction; needs `features`. `variant`: `pca` (default), `mds`, `tsne`, `umap` (extra `bitig[cluster]`); `n_components` (default 2) plus the underlying estimator's own keyword arguments. |
| `cluster` | Clustering; needs `features`. `variant`: `hierarchical` (default; `n_clusters`, `linkage`, `metric`), `kmeans` (`n_clusters`, `random_state`, `n_init`), `hdbscan` (`min_cluster_size`, `min_samples`, `metric`; extra `bitig[cluster]`). |
| `consensus` | Bootstrap consensus tree. Params: `mfw_bands` (default `[100, 200, 300]`), `replicates` (default 20), `subsample` (default 0.8), `support_threshold` (default 0.5), `seed`. The result holds `newick`, `consensus_clades` (the clades of the tree) and `support` (every clade seen); see [Methods](../concepts/methods.md#bootstrapconsensus). |
| `classify` | sklearn classifier; needs `features` and a `group_by` label on every document (it fails and names the unlabelled ones otherwise). `estimator`: `logreg` (default), `svm_linear`, `svm_rbf`, `rf`, `hgbm`. Cross-validation in a `cv:` block (below). |
| `bayesian` | Wallace–Mosteller attribution; needs `features` and `group_by`. Param: `prior_alpha` (default 1.0). |
| `rolling_delta` | Rolling Delta over long texts; needs `group_by` and `target_ids`. Every `target_ids` entry must be a document in the corpus. Params: `window_size`, `step`, `base_delta`, `mfw_n`, `lowercase`. |
| `verify` | General Impostors verification; needs `group_by`, `target_ids` and `candidate`. Every `target_ids` entry must be a document in the corpus. Params: `n_iter`, `feature_frac`, `impostor_n`, `base_delta`, `mfw_n`, `lowercase`, `threshold`, `seed`. When authors have different numbers of documents, each iteration draws the same number for the candidate and every sampled impostor, with a warning; see [Verification](../forensic/verification.md). |

### cv (classify)

```yaml
cv:
  kind: stratified          # stratified | loao | leave_one_text_out
  folds: 5                  # number of folds (default 5)
  groups_from: work         # loao only: metadata column to group folds by
```

`loao` requires `groups_from`. It is refused when every `group_by` value occurs in only one group
(a relabelling of `group_by`, or a coarsening such as nationality for authors).

## output

```yaml
output:
  dir: results/         # default
  timestamp: true       # wrap runs in timestamped subdirectories
```

`bitig run --output` and `--name` override these.

## viz, report, cache

*Accepted but currently not used.* `bitig run` always writes each method's default figure
as PNG; build reports with [`bitig report`](cli.md#bitig-report-run-dir) and manage the
spaCy cache with [`bitig cache`](cli.md#cache).

```yaml
viz:
  format: [pdf, png]    # pdf | png | svg | eps | tiff
  dpi: 300
  style: default
  palette: colorblind

report:
  format: none          # html | md | none
  offline: false
  include: [corpus, config, provenance, results]
  title: null

cache:
  dir: .bitig/cache
  reuse: true
```

## A realistic multi-method example

```yaml
name: federalist
seed: 42
output: { dir: results, timestamp: false }

corpus:
  path: corpus
  metadata: corpus/metadata.tsv
  filter:
    role: [train]

features:
  - id: mfw200
    type: mfw
    n: 200
    scale: zscore
    lowercase: true

methods:
  - id: burrows
    kind: delta
    variant: burrows
    features: mfw200
    group_by: author

  - id: pca
    kind: reduce
    features: mfw200
    params: { n_components: 2 }

  - id: ward
    kind: cluster
    features: mfw200
    params: { n_clusters: 3, linkage: ward }

  - id: zeta_h_m
    kind: zeta
    group_by: author
    params:
      top_k: 50
      group_a: Hamilton
      group_b: Madison

  - id: logreg
    kind: classify
    features: mfw200
    group_by: author
    estimator: logreg
    cv: { kind: stratified, folds: 3 }
```
