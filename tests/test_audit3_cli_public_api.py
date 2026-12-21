"""The public names do not depend on which optional extras are installed."""

import bitig


def test_optional_classes_are_always_exported() -> None:
    for name in (
        "BayesianAuthorshipAttributor",
        "ContextualEmbeddingExtractor",
        "HierarchicalGroupComparison",
        "SentenceEmbeddingExtractor",
    ):
        assert name in bitig.__all__
        assert hasattr(bitig, name)
    assert not hasattr(bitig, "_EMBEDDINGS_AVAILABLE")
    assert not hasattr(bitig, "_BAYESIAN_AVAILABLE")
