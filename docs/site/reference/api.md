# Python API

Auto-generated from the source via mkdocstrings. Every symbol listed below is re-exported
at `bitig` top level (unless otherwise noted).

## Corpus

::: bitig.corpus.Corpus
    options:
      show_root_full_path: false

::: bitig.corpus.Document
    options:
      show_root_full_path: false

::: bitig.io.ingest.load_corpus

::: bitig.io.ingest.load_metadata

## Features

::: bitig.features.base.FeatureMatrix
    options:
      show_root_full_path: false

::: bitig.features.base.BaseFeatureExtractor
    options:
      show_root_full_path: false

::: bitig.features.mfw.MFWExtractor
    options:
      show_root_full_path: false

::: bitig.features.ngrams.CharNgramExtractor
    options:
      show_root_full_path: false

::: bitig.features.ngrams.WordNgramExtractor
    options:
      show_root_full_path: false

::: bitig.features.pos.PosNgramExtractor
    options:
      show_root_full_path: false

::: bitig.features.dependency.DependencyBigramExtractor
    options:
      show_root_full_path: false

::: bitig.features.function_words.FunctionWordExtractor
    options:
      show_root_full_path: false

::: bitig.features.punctuation.PunctuationExtractor
    options:
      show_root_full_path: false

::: bitig.features.readability.ReadabilityExtractor
    options:
      show_root_full_path: false

::: bitig.features.sentence_length.SentenceLengthExtractor
    options:
      show_root_full_path: false

::: bitig.features.lexical_diversity.LexicalDiversityExtractor
    options:
      show_root_full_path: false

::: bitig.features.embeddings.SentenceEmbeddingExtractor
    options:
      show_root_full_path: false

::: bitig.features.embeddings.ContextualEmbeddingExtractor
    options:
      show_root_full_path: false

## Methods

### Delta

::: bitig.methods.delta.burrows.BurrowsDelta
    options:
      show_root_full_path: false

::: bitig.methods.delta.cosine.CosineDelta
    options:
      show_root_full_path: false

::: bitig.methods.delta.eder.EderDelta
    options:
      show_root_full_path: false

::: bitig.methods.delta.eder.EderSimpleDelta
    options:
      show_root_full_path: false

::: bitig.methods.delta.argamon.ArgamonLinearDelta
    options:
      show_root_full_path: false

::: bitig.methods.delta.argamon.QuadraticDelta
    options:
      show_root_full_path: false

`RollingDelta`, which `bitig run` uses for `rolling_delta`, is imported from
`bitig.methods.rolling_delta`, not from `bitig` top level.

::: bitig.methods.rolling_delta.RollingDelta
    options:
      show_root_full_path: false

### Zeta

::: bitig.methods.zeta.ZetaClassic
    options:
      show_root_full_path: false

::: bitig.methods.zeta.ZetaEder
    options:
      show_root_full_path: false

### Dimensionality reduction

::: bitig.methods.reduce.PCAReducer
    options:
      show_root_full_path: false

::: bitig.methods.reduce.MDSReducer
    options:
      show_root_full_path: false

::: bitig.methods.reduce.TSNEReducer
    options:
      show_root_full_path: false

::: bitig.methods.reduce.UMAPReducer
    options:
      show_root_full_path: false

### Clustering

::: bitig.methods.cluster.HierarchicalCluster
    options:
      show_root_full_path: false

::: bitig.methods.cluster.KMeansCluster
    options:
      show_root_full_path: false

::: bitig.methods.cluster.HDBSCANCluster
    options:
      show_root_full_path: false

::: bitig.methods.consensus.BootstrapConsensus
    options:
      show_root_full_path: false

### Classification

::: bitig.methods.classify.build_classifier

::: bitig.methods.classify.cross_validate_bitig

### Bayesian

::: bitig.methods.bayesian.BayesianAuthorshipAttributor
    options:
      show_root_full_path: false

::: bitig.methods.bayesian.HierarchicalGroupComparison
    options:
      show_root_full_path: false

## Results

::: bitig.result.Result
    options:
      show_root_full_path: false

::: bitig.provenance.Provenance
    options:
      show_root_full_path: false

## Forensic

`GeneralImpostors`, `Unmasking` and `CalibratedScorer` are re-exported at `bitig` top level;
`compute_pan_report` and `PANReport` are imported from `bitig.forensic`.

::: bitig.forensic.verify.GeneralImpostors
    options:
      show_root_full_path: false

`GeneralImposters`, the corpus-level version `bitig run` uses for `verify`, is imported from
`bitig.methods.imposters`, not from `bitig` top level.

::: bitig.methods.imposters.GeneralImposters
    options:
      show_root_full_path: false

::: bitig.forensic.unmasking.Unmasking
    options:
      show_root_full_path: false

::: bitig.forensic.char_ngrams.CategorizedCharNgramExtractor
    options:
      show_root_full_path: false

::: bitig.forensic.distortion.distort_corpus

::: bitig.forensic.distortion.distort_text

::: bitig.forensic.lr.CalibratedScorer
    options:
      show_root_full_path: false

::: bitig.forensic.lr.log_lr_from_probs

::: bitig.forensic.lr.log_lr_from_probs_with_priors

::: bitig.forensic.metrics.compute_pan_report

::: bitig.forensic.metrics.PANReport
    options:
      show_root_full_path: false

## Cases

The Forensic Lab case API is imported from `bitig.cases`, not from `bitig` top level.

::: bitig.cases.Case
    options:
      show_root_full_path: false

::: bitig.cases.SealVerification
    options:
      show_root_full_path: false

## Runner

::: bitig.runner.run_study

::: bitig.config.resolve.load_config

::: bitig.config.resolve.resolve_config

::: bitig.config.schema.StudyConfig
    options:
      show_root_full_path: false

## Reporting

`build_report` is re-exported at `bitig` top level; `build_forensic_report` is imported from
`bitig.report`.

::: bitig.report.render.build_report

::: bitig.report.render.build_forensic_report

## Visualisation

::: bitig.viz.mpl.plot_scatter_2d

::: bitig.viz.mpl.plot_dendrogram

::: bitig.viz.mpl.plot_distance_heatmap

::: bitig.viz.mpl.plot_confusion_matrix

::: bitig.viz.mpl.plot_feature_importance

::: bitig.viz.mpl.plot_zeta

`plot_bootstrap_consensus_tree` is imported from `bitig.viz`, not from `bitig` top level.

::: bitig.viz.mpl.plot_bootstrap_consensus_tree

::: bitig.viz.style.apply_publication_style

::: bitig.viz.style.figure_size


## Languages and preprocessing

`LANGUAGES` is the registry that maps language codes to `LanguageSpec` records.

::: bitig.languages.get_language

::: bitig.languages.registry.LanguageSpec
    options:
      show_root_full_path: false

::: bitig.preprocess.pipeline.SpacyPipeline
    options:
      show_root_full_path: false

::: bitig.preprocess.pipeline.ParsedCorpus
    options:
      show_root_full_path: false
