# Results & provenance

Every method returns a `Result` — the shared return type across bitig.

## The Result

```python
@dataclass
class Result:
    method_name: str
    params: dict[str, Any]
    values: dict[str, Any]          # JSON-safe (ndarray encoded as {"__ndarray__": ...})
    tables: list[pd.DataFrame]      # exported as parquet
    figures: list[Any]              # matplotlib figures or raw bytes
    provenance: Provenance | None
```

### Persistence

```python
result.save("results/demo/pca")   # writes result.json + table_*.parquet
```

`result.save(directory)` writes:

- `result.json` — `method_name`, `params`, `values` (with numpy encoded), `provenance`
- `table_0.parquet`, `table_1.parquet`, … — one per DataFrame in `tables`
- No figures: `Result.save` leaves them to the viz layer. `bitig run` renders a default
  figure per method where one applies (for example `scatter.png` for reducers,
  `dendrogram.png` for hierarchical clustering, `consensus_tree.png` for consensus trees,
  `zeta.png` for Zeta)

Round-trip with `Result.from_json("results/demo/pca/result.json")`. Tables are not reloaded;
read `table_*.parquet` with pandas.

A figure can be drawn again from a saved result. For a consensus tree:

```python
from bitig import Result
from bitig.viz import plot_bootstrap_consensus_tree

result = Result.from_json("results/demo/consensus/result.json")
fig = plot_bootstrap_consensus_tree(
    result.values["support"],
    result.values["document_ids"],
    clades=result.values["consensus_clades"],
)
```

This is the tree of the result's Newick string, and each percentage is the support of the clade it
stands on. Without `clades` (a result saved by an earlier version may lack them) the tree is built
from `support` alone, with a warning, because the number of trees behind each clade is then unknown.

## Provenance

The `.provenance` of every Result written by `bitig run` carries the full reproducibility
envelope:

```python
@dataclass
class Provenance:
    bitig_version: str
    python_version: str
    spacy_model: str
    spacy_version: str
    corpus_hash: str
    feature_hash: str | None
    seed: int
    timestamp: datetime
    resolved_config: dict[str, Any]
    # Forensic (all optional):
    questioned_description: str | None
    known_description: str | None
    hypothesis_pair: str | None
    acquisition_notes: str | None
    custody_notes: str | None
    source_hashes: dict[str, str]
    corpus_hash_scheme: int         # 2 for current corpus hashes
    library_versions: dict[str, str]
```

A Result you create through the Python API has `provenance=None` until you assign one.
`Provenance.current(...)` builds a record from the runtime + your inputs.
`Provenance.from_dict(...)` round-trips from a saved `result.json`.

`feature_hash` is null for `zeta`, `consensus`, `rolling_delta` and `verify`, which do not use a
study feature. `library_versions` covers numpy, scipy, scikit-learn, pandas, textstat, nltk and
pyphen, plus umap-learn, numba, hdbscan, spacy-stanza and stanza when they are installed.

### Reproducibility contract

Two runs of the same `study.yaml` against the same corpus with the same seed, in the same
environment (Python and library versions, which `python_version` and `library_versions` record),
produce **identical result values**, up to floating-point rounding in the last digits, which multithreaded BLAS can vary.
`result.json` is not byte-identical: `provenance.timestamp` records when each run happened.
The runner threads `cfg.seed` (unless a method sets its own) into:

- `random_state` of every reducer (PCA, MDS, t-SNE, UMAP) and of k-means
- `random_state` of every `classify` estimator, and the Stratified K-Fold shuffle
- the `seed` of `consensus` and `verify` (General Impostors)

Hierarchical clustering, HDBSCAN and Delta are deterministic. Non-determinism beyond
floating-point rounding would be a bug — please report.

## Loading multi-method runs

`bitig run study.yaml` produces a directory structure:

```
results/demo/
├── resolved_config.json
├── burrows/
│   ├── result.json
│   └── confusion_matrix.png
├── pca/
│   ├── result.json
│   ├── scatter.png         # default figure
│   └── pca_biplot.png
└── zeta/
    ├── result.json
    ├── table_0.parquet
    ├── table_1.parquet
    └── zeta.png
```

A method that fails leaves an `error.txt` with the traceback in its directory, and
`bitig run` then exits with code 1. A directory that already holds a run is refused
unless you pass `--overwrite`; the previous outputs are then removed only once the new corpus
and features are ready.

`build_report("results/demo", output="report.html")` loads every `result.json` under the
directory and renders a single HTML report.

## Next

- [Forensic toolkit](../forensic/index.md) — where Provenance's forensic fields come
  into play.
