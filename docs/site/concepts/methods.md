# Methods

Methods turn a `FeatureMatrix` into a `Result`. Every method is `sklearn`-compatible
where it makes sense (`fit`, `predict`, `fit_transform`).

## Attribution — Delta variants

All Delta variants share `_DeltaBase`, work on z-scored features, and produce a
nearest-centroid classifier.

| Class | Distance | Reference |
|---|---|---|
| `BurrowsDelta` | mean absolute L1 | Burrows 2002 |
| `ArgamonLinearDelta` | L2 (Euclidean) | Argamon 2008 |
| `QuadraticDelta` | squared L2 | — |
| `CosineDelta` | 1 − cosine similarity | Smith & Aldridge 2011 |
| `EderDelta` | frequency-rank-weighted L1 | Eder 2015 |
| `EderSimpleDelta` | summed L1 (unweighted) | Eder 2017 |

```python
from bitig import MFWExtractor, BurrowsDelta
fm = MFWExtractor(n=200, scale="zscore", lowercase=True).fit_transform(corpus)
y = np.array(corpus.metadata_column("author"))
clf = BurrowsDelta().fit(fm, y)
predictions = clf.predict(fm)       # nearest-centroid labels
probs = clf.predict_proba(fm)       # softmax over negative distances
```

### BurrowsDelta
`BurrowsDelta()`

*Use when:* you have 2+ candidate authors with ~2000+ words of known writing each and
want to rank which one most likely wrote a questioned document.
*Don't use when:* you have only one candidate (use `GeneralImpostors` verification
instead), or when documents are shorter than ~500 words (signal gets noisy).
*Expect:* a distance score per candidate; lowest distance is the predicted author.

The classic Burrows (2002) method: z-score features, mean-absolute-difference (L1)
distance to each candidate's centroid. Good default for literary English.

### CosineDelta
`CosineDelta()`

*Use when:* you want a modern default for Delta-family attribution — cosine is robust
to document-length differences and less sensitive to outlier words than L1.
*Don't use when:* your corpus mixes wildly different genres without care; cosine is
less diagnostic when topic dominates style.
*Expect:* a distance score per candidate in `[0, 2]`; lowest distance wins.

Smith & Aldridge (2011). Standard choice in modern stylometry; often the best
single-method baseline before tuning.

### EderDelta / EderSimpleDelta
`EderDelta()`, `EderSimpleDelta()`

*Use when:* you want to dampen noisy low-frequency words in the MFW tail — `EderDelta`
weights each feature by its frequency rank, so less-frequent features contribute less.
*Don't use when:* your MFW list is already short (n < 100); there's little tail to down-
weight.
*Expect:* same shape as Burrows Delta; different ranking when tail-MFW contributions
would otherwise dominate.

`EderDelta` (Eder 2015) weights the i-th most frequent of n features by `(n - i) / n`;
the columns must be in frequency order, as `MFWExtractor` returns them. Other feature types raise
a `UserWarning`.
`EderSimpleDelta` is the summed L1 distance with no weights. It differs from
`BurrowsDelta` (mean L1) only by the constant factor n, so it ranks candidates exactly
as Burrows does.

### ArgamonLinearDelta
`ArgamonLinearDelta()`

*Use when:* you specifically want Euclidean (L2) distance rather than L1 — appropriate
when features are approximately Gaussian after z-scoring.
*Don't use when:* the MFW distribution is skewed enough to produce outliers; L2
penalises outliers quadratically. Prefer `CosineDelta` or `BurrowsDelta`.
*Expect:* a distance score per candidate; same ranking shape as other Deltas with
different sensitivity to large per-feature deviations.

Argamon (2008). Probabilistic interpretation of Delta under a Gaussian generative
model.

### QuadraticDelta
`QuadraticDelta()`

*Use when:* you want to replicate experiments that use squared-L2 distance — equivalent
to Argamon Delta without the square root.
*Don't use when:* you need a calibrated distance for downstream combining; squared
distances aren't a proper metric.
*Expect:* a distance score per candidate; monotonic with Argamon Linear Delta so
ranking is identical.

## Contrast — Zeta

Craig's Zeta (`ZetaClassic`) and a variant with smoothed counts (`ZetaEder`) extract the
vocabulary most preferred by one author group versus another.

```python
from bitig.methods.zeta import ZetaClassic
result = ZetaClassic(group_by="author", top_k=50, group_a="Hamilton", group_b="Madison").fit_transform(corpus)
df_a, df_b = result.tables   # top-k A-preferred / B-preferred words with proportions
```

A word's proportion in a group is the share of the group's **whole documents** that contain it.
bitig does not cut texts into equal-sized segments first, as Craig & Kinney (2009) do, so a longer
text contains more words simply by being longer, and length can look like style. An example with one
author only: the 51 Hamilton papers of the Federalist corpus, every second one shortened to its first
500 words. The whole papers score up to 1.00 (`publius`, `found`, `had`, `could`), the shortened ones
no higher than 0.12. With all papers cut into 500-word pieces, the highest score of the first group
is 0.27. (The shortened group is then led by `york`, 0.64: every piece it has left is the opening of
a paper, with the address to the people of New York.)

Unless your texts are of similar length, cut them into equal pieces first. bitig has no option for
this; a few lines of Python do it:

```python
from bitig import Corpus, Document

def cut_equal(corpus, size=1000):
    pieces = []
    for doc in corpus.documents:
        words = doc.text.split()
        for n, start in enumerate(range(0, len(words) - size + 1, size), start=1):
            text = " ".join(words[start : start + size])
            pieces.append(Document(id=f"{doc.id}_{n}", text=text, metadata=dict(doc.metadata)))
    return Corpus(documents=pieces, language=corpus.language)

result = ZetaClassic(group_by="author", group_a="Hamilton", group_b="Madison").fit_transform(
    cut_equal(corpus)
)
```

The words left over at the end of a text are dropped, and a text shorter than `size` drops out
entirely, so choose a `size` that your shortest text reaches. The proportions are then shares of
pieces, and a long text counts with more pieces than a short one. For `bitig zeta`, `bitig run` or a
Case, save the pieces as files and use those:

```python
from pathlib import Path

out = Path("corpus_cut")
out.mkdir()
rows = ["filename\tauthor"]
for doc in cut_equal(corpus).documents:
    (out / f"{doc.id}.txt").write_text(doc.text, encoding="utf-8")
    rows.append(f"{doc.id}.txt\t{doc.metadata['author']}")
(out / "metadata.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
```

Give `group_a` and `group_b` together or not at all (default: the two groups with the most
documents). Unknown or identical groups raise `ValueError`. Words with equal scores are listed
alphabetically, which also decides which of them make the `top_k` cut.

### ZetaClassic
`ZetaClassic(group_by=..., top_k=..., group_a=..., group_b=...)`

*Use when:* you have two pre-defined author groups (or authors) and want to know which
words each group prefers over the other — Craig's classic Zeta.
*Don't use when:* you only want to rank one unknown document against candidates (use a
Delta instead), or when your groups are very small (<10 docs each).
*Expect:* two tables of top-k words; each word has a proportion-in-A and
proportion-in-B; large differences are the distinctive vocabulary.

### ZetaEder
`ZetaEder(group_by=..., top_k=..., group_a=..., group_b=...)`

*Use when:* your two groups differ in size and you want the proportions smoothed: each is
`(count + 0.5) / (n + 1)`, which pulls it toward 0.5, more strongly in the smaller group.
*Don't use when:* you're reproducing Burrows/Craig-era results for comparison; use
`ZetaClassic` for historical parity.
*Expect:* same output shape as `ZetaClassic`. With two groups of equal size n, every score is the
classic score times n / (n + 1), so the ranking is the same apart from the order of tied words.

Despite its name this is not `zeta.eder` of the R package stylo, which computes
(p_A − p_B) / (p_A + p_B) and drops words scoring +1 or −1. The two word lists are not comparable.

## Dimensionality reduction

All reducers accept a `FeatureMatrix` and return a `Result` with 2-D / n-D coordinates
in `values["coordinates"]`. Keyword arguments are passed unchanged to the underlying
scikit-learn (or `umap-learn`) estimator, so the parameters below are theirs.

### PCAReducer
`PCAReducer(n_components=2)`

*Use when:* you want a fast, interpretable 2-D or 3-D projection where axes are
orthogonal variance directions. Default choice for "plot my corpus" questions.
*Don't use when:* authorship differences are highly non-linear; PCA's linear axes will
miss curved manifolds.
*Expect:* `coordinates` (n_docs × n_components) + `explained_variance_ratio` per
component + `loadings` (n_components × n_features).

### UMAPReducer
`UMAPReducer(n_components=2, n_neighbors=15, min_dist=0.1)`

*Use when:* you want a non-linear projection that preserves local *and* global
structure — typically the best-looking 2-D visualisation of stylometric features.
*Don't use when:* you need reproducibility without pinning a seed — UMAP is
stochastic. Always set `random_state`.
*Expect:* `coordinates` (n_docs × n_components). Requires `bitig[cluster]`.

### TSNEReducer
`TSNEReducer(n_components=2, perplexity=30)`

*Use when:* you want a non-linear projection that emphasises local neighbourhood
structure — authors cluster tightly.
*Don't use when:* you need inter-cluster distances to be meaningful (t-SNE warps them),
or when you plan to use the coordinates as features for a downstream method.
*Expect:* `coordinates` (n_docs × n_components). Non-deterministic without
`random_state`. `perplexity` must be smaller than the number of documents.

### MDSReducer
`MDSReducer(n_components=2)`

*Use when:* you want a projection that tries to preserve the pairwise (Euclidean)
distances between feature vectors as literally as possible — good for interpreting dendrogram + scatter together.
*Don't use when:* you have a large corpus (>500 docs); MDS scales poorly.
*Expect:* `coordinates` (n_docs × n_components) + `stress` (lower = better fit).
Metric MDS is the default; with scikit-learn ≥ 1.8 pass `metric_mds=False` for
non-metric MDS (the old boolean `metric=True/False` is deprecated
since 1.8 and rejected by 1.10).

## Clustering

Clusterers accept a `FeatureMatrix` and produce cluster labels; hierarchical clustering
also returns the linkage matrix for dendrograms.

### HierarchicalCluster
`HierarchicalCluster(n_clusters=2, linkage="ward", metric="euclidean")`

*Use when:* you want a dendrogram — the canonical stylometry visualisation — where
leaves are documents and branch heights are distances.
*Don't use when:* your corpus is large enough (>2000 docs) that dendrogram inspection
is no longer practical.
*Expect:* `labels` (n_docs,), cut at `n_clusters`, + `linkage` (the scipy linkage
matrix) usable with `scipy.cluster.hierarchy.dendrogram`. `metric` is ignored for
`"ward"`, which always uses Euclidean distance.

Supported linkages: `"ward"` (default, variance-minimising), `"average"`, `"complete"`,
`"single"`.

### KMeansCluster
`KMeansCluster(n_clusters=3, random_state=42)`

*Use when:* you have a rough expected cluster count and want spherical clusters of
comparable size — fastest clustering option.
*Don't use when:* cluster sizes are very unequal, cluster shapes are elongated, or you
don't know `n_clusters` ahead of time (use `HDBSCANCluster`).
*Expect:* `labels` (n_docs,) + `centers` (cluster centroids) + `inertia`. Set
`random_state` for reproducible labels (default `None`).

### HDBSCANCluster
`HDBSCANCluster(min_cluster_size=5)`

*Use when:* you don't know the cluster count ahead of time, expect variable cluster
density, or want "noise" points to be labelled as outliers (-1).
*Don't use when:* your corpus is small (<30 docs); HDBSCAN's density estimates get
unstable.
*Expect:* `labels` (n_docs,) with -1 for noise; `probabilities` (cluster-membership
confidence). Requires `bitig[cluster]`.

## Consensus trees

### BootstrapConsensus
`BootstrapConsensus(mfw_bands=[100, 200, 300], replicates=100)` (`mfw_bands` is required;
`replicates` defaults to 100). It takes a `Corpus` and fits its own MFW features.

*Use when:* you want robustness evidence for a dendrogram — build it again with different
numbers of MFW and different subsets of the documents, and see which clades survive.
*Don't use when:* you need one quick visualisation; bootstrap runs many feature-extraction +
clustering cycles.
*Expect:* a Newick consensus tree with clade-support values. Each replicate also
subsamples documents (`subsample`, default 0.8), so a clade's support is the fraction of
trees **containing all of its members** in which it appears as a clade.
Each tree uses z-scored MFW and Ward linkage on Euclidean distances. Document names with
spaces, commas, parentheses or similar characters are quoted in the Newick string.

The consensus tree is built from the clades with support strictly above `support_threshold`
(default 0.5) that could have appeared in at least a tenth of the trees, and in at least two. They
are taken in descending support, and a clade that contradicts one
already taken is skipped. Every document is therefore a leaf exactly once, and documents that no
clade resolves share a polytomy. `values["consensus_clades"]` lists the accepted clades with their
members, support and number of eligible trees; `values["support"]` holds the support of every
clade seen, including those left out.

With document subsampling, a large clade fits into few subsamples, so the tree mostly shows small
groups: at most 3 to 5 papers for the 71 Federalist papers of known authorship (bands 100 to 500,
20 replicates, four seeds). With `subsample=1.0` only the MFW bands vary, and the replicates within
a band are identical.
Below a `subsample` of about 0.35 even pairs of documents rarely share enough trees; if no clade meets
the minimum, the tree is unresolved and bitig warns.

Eder (2017) bootstraps across MFW bands; bitig additionally subsamples documents, which
Eder's method does not.

## Classification + CV

Any sklearn classifier (`"logreg"`, `"svm_linear"`, `"svm_rbf"`, `"rf"`, `"hgbm"`) via
`build_classifier(name, **kwargs)`, plus
`cross_validate_bitig(clf, None, y, extractor=..., corpus=..., cv_kind=..., groups_from=...)`,
which refits the feature extractor inside each training fold so held-out documents never
shape the vocabulary or z-scores. (Passing a precomputed `fm` instead is allowed but
leaks test documents into the features if `fm` was fit on all of them.)

*Use when:* you have labelled documents (author or group) and want standard ML
performance numbers — accuracy, per-class precision / recall / F1.
*Don't use when:* you have fewer than ~20 documents per class; CV becomes statistically
meaningless. Also don't use for single-case verification (use `GeneralImpostors`).
*Expect:* a dict with `accuracy`, the out-of-fold `predictions`, a `per_class`
`classification_report` dict, and `proba` / `classes` when the classifier has
`predict_proba`.

Three CV strategies (`cv_kind`):

- `stratified` (default) — StratifiedKFold with `folds` splits (default 5); `seed`
  controls the shuffle. Documents by the same author can sit in both training and test
  folds, which is what attribution needs.
- `loao` — LeaveOneGroupOut over `groups_from`. Use it as *leave-one-author-out* when
  the target is **not** the author (e.g. period, genre, L1 group): pass the per-document
  author as `groups_from`, so every test document comes from an author the model never
  saw and the score cannot ride on author identity. For attribution (target = author),
  leave-one-author-out holds out a class absent from training; when every class of `y`
  occurs in only one group (a relabelling, or a coarsening such as nationality for authors)
  it raises `ValueError`.
- `leave_one_text_out` — LeaveOneOut

`"hgbm"` needs at least 2 × `min_samples_leaf` (by default 40) documents in each training fold to
make any split, and warns when a fold is smaller.

## Bayesian

### BayesianAuthorshipAttributor
`BayesianAuthorshipAttributor()`

*Use when:* you want posterior probabilities over N candidate authors with principled
Dirichlet smoothing — the Wallace–Mosteller Federalist approach.
*Don't use when:* your features are scaled. It expects raw counts
(`MFWExtractor(scale="none")`): z-scores are refused, and `"l1"` frequencies are so small that
the prior swamps them.
*Expect:* `predict_proba` returns per-document posterior probability vectors over
candidates. No need for `bitig[bayesian]` — this variant is pure NumPy.

### HierarchicalGroupComparison
`HierarchicalGroupComparison(group_by=..., chains=2, samples=500, tune=500, seed=42)`,
then `.fit_transform(fm, y, groups)`

*Use when:* you want to test whether two author populations differ systematically in a
stylistic feature, with full per-author uncertainty — a PyMC varying-intercept model.
*Don't use when:* you only have one author per group (no pooling signal) or need a
fast screening method (MCMC sampling is slow; use a frequentist Zeta first).
*Expect:* `fit_transform(fm, y, groups)` takes per-document author labels `y` and
group labels `groups` and fits one model per column of `fm` (two or more groups are
allowed). It returns a dict `{"results": [...]}`, one entry per feature, holding the
arviz summary of the group means (`mu_group`) and SDs (`sigma_group`) on the
standardised feature scale, plus the mean and SD to map back. `divergences` counts the
divergent transitions; a `UserWarning` is raised when there are any. NaN or infinite values
raise `ValueError`. Requires `bitig[bayesian]`.

## Forensic methods

Under `bitig.forensic`:

*Use when:* you want bitig's one-case verification or calibration layer — see the
dedicated [Forensic toolkit](../forensic/index.md) pages for gloss-per-method detail.
*Don't use when:* you have a closed candidate set and just want attribution — use
Delta variants above.
*Expect:* scores in [0, 1] (not LRs; high favours the same author for `GeneralImpostors`, low
for `Unmasking`) and, via `CalibratedScorer` fitted
on held-out trials, calibrated posteriors and per-trial log-LRs.

| Method | Task | Reference |
|---|---|---|
| `GeneralImpostors` | one-class verification | Koppel & Winter 2014 |
| `Unmasking` | comparison of two long texts (mean accuracy while features are removed; low = more same-author-like) | Koppel & Schler 2004; Koppel, Schler & Bonchek-Dokow 2007 |
| `CalibratedScorer` | Platt / isotonic calibration of any scorer | Platt 1999; Niculescu-Mizil & Caruana 2005 |

See [Forensic toolkit](../forensic/index.md).

## Next

- [Results & provenance](results.md) — what every method returns.
