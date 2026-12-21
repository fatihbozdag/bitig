"""Libraries whose version is recorded with every result."""

from __future__ import annotations

from importlib import metadata

from bitig.provenance import library_versions


def test_optional_result_shaping_libraries_are_recorded(monkeypatch) -> None:
    def version(name: str) -> str:
        return f"{name}-version"

    monkeypatch.setattr(metadata, "version", version)
    library_versions.cache_clear()
    try:
        recorded = library_versions()
    finally:
        library_versions.cache_clear()
    for name in ("umap-learn", "numba", "hdbscan", "spacy-stanza", "stanza"):
        assert recorded[name] == f"{name}-version"


def test_libraries_that_are_not_installed_are_left_out(monkeypatch) -> None:
    def version(name: str) -> str:
        if name == "hdbscan":
            raise metadata.PackageNotFoundError(name)
        return "1"

    monkeypatch.setattr(metadata, "version", version)
    library_versions.cache_clear()
    try:
        assert "hdbscan" not in library_versions()
    finally:
        library_versions.cache_clear()
