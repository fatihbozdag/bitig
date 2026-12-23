"""High-level spaCy parsing wrapper, DocBin-cached."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import spacy
from spacy.language import Language
from spacy.tokens import Doc, DocBin

from bitig.corpus import Corpus, Document
from bitig.languages import LANGUAGES, get_language
from bitig.plumbing.logging import get_logger
from bitig.preprocess.cache import DocBinCache, cache_key

_log = get_logger(__name__)


class ParsedCorpus:
    """A corpus paired with its parsed spaCy `Doc` objects (index-aligned)."""

    def __init__(self, corpus: Corpus, docs: list[Doc]) -> None:
        if len(corpus) != len(docs):
            raise ValueError("corpus and docs must have the same length")
        self.corpus = corpus
        self._docs = docs

    def __len__(self) -> int:
        return len(self._docs)

    def spacy_docs(self) -> Iterator[Doc]:
        return iter(self._docs)

    def pairs(self) -> Iterator[tuple[Document, Doc]]:
        return zip(self.corpus.documents, self._docs, strict=True)


class SpacyPipeline:
    """Parse a `Corpus` into spaCy `Doc`s, caching results as `DocBin` blobs on disk.

    Supports two backends behind a single interface:
      - ``backend="spacy"``        — ``spacy.load(model)``
      - ``backend="spacy_stanza"`` — ``spacy_stanza.load_pipeline(lang=model)``

    Both produce native spaCy ``Doc`` objects so downstream extractors don't care which backend
    produced them. When ``language``/``backend``/``model`` are omitted, defaults come from the
    ``bitig.languages`` registry — English resolves to ``backend="spacy"`` with
    ``model="en_core_web_trf"``.
    """

    def __init__(
        self,
        *,
        language: str = "en",
        model: str | None = None,
        backend: Literal["spacy", "spacy_stanza"] | None = None,
        cache_dir: Path | str = ".bitig/cache/docbin",
        exclude: list[str] | None = None,
    ) -> None:
        spec = get_language(language)
        self.language = spec.code
        self.model = model if model is not None else spec.default_model
        self.backend = backend if backend is not None else spec.backend
        self.exclude = list(exclude or [])
        self.cache = DocBinCache(Path(cache_dir))
        self._nlp: Language | None = None

    @property
    def nlp(self) -> Language:
        if self._nlp is None:
            if self.backend == "spacy_stanza":
                if self.exclude:
                    _log.warning(
                        "exclude=%s ignored on spacy_stanza backend "
                        "(Stanza attributes are set in the tokenizer, not pipeline components)",
                        self.exclude,
                    )
                try:
                    import spacy_stanza
                except ImportError as e:
                    raise ImportError(
                        "bitig requires spacy-stanza for the 'spacy_stanza' backend. "
                        "Install with: uv pip install 'bitig[turkish]'"
                    ) from e
                _log.info("loading Stanza pipeline via spacy-stanza: lang=%s", self.model)
                try:
                    # Stanza otherwise fetches its model index on every load, so an
                    # installed model would not load without a network.
                    self._nlp = spacy_stanza.load_pipeline(
                        self.model, download_method="reuse_resources"
                    )
                except OSError as e:
                    # Stanza downloads a missing model itself; without a network that ends in
                    # a requests error, which is an OSError too.
                    raise RuntimeError(
                        f"Stanza model for language {self.model!r} not found or not downloadable. "
                        f"Run: python -c \"import stanza; stanza.download('{self.model}')\""
                    ) from e
            else:
                _log.info("loading spaCy model: %s", self.model)
                try:
                    self._nlp = spacy.load(self.model, exclude=self.exclude)
                except OSError as e:
                    # E050 is "model not found"; a broken install keeps spaCy's own message.
                    if "[E050]" not in str(e):
                        raise
                    raise OSError(
                        f"spaCy model {self.model!r} is not installed. "
                        f"Install it with: python -m spacy download {self.model} "
                        f"(or name an installed spaCy model instead)"
                    ) from e
        return self._nlp

    @property
    def spacy_version(self) -> str:
        return str(spacy.__version__)

    @property
    def backend_version(self) -> str:
        """Structured version string used in cache keys.

        Native backend: ``'spacy=<v>;model=<v>'`` (the installed model package's version).
        Stanza backend: ``'spacy_stanza=<v>;stanza=<v>'`` — structurally distinct from native, so
        cross-backend cache collisions are impossible.
        """
        from importlib.metadata import PackageNotFoundError, version

        if self.backend == "spacy_stanza":
            return f"spacy_stanza={version('spacy_stanza')};stanza={version('stanza')}"
        # The model package version is part of the key: an upgraded model must not
        # reuse parses from the old one (audit 2026-09-26 P3).
        try:
            model_version = version(self.model)
        except (PackageNotFoundError, ValueError):
            model_version = "unknown"
        return f"spacy={self.spacy_version};model={model_version}"

    def _key(self, doc: Document, backend_version: str | None = None) -> str:
        model_version = str(self.nlp.meta.get("version", ""))
        return cache_key(
            doc.hash,
            self.model,
            backend_version or self.backend_version,
            self.exclude,
            model_version,
        )

    def parse(self, corpus: Corpus) -> ParsedCorpus:
        parsed: list[Doc | None] = []
        to_parse_indices: list[int] = []
        to_parse_texts: list[str] = []

        # Load first: a missing backend then raises the install hint, not a metadata error.
        _ = self.nlp
        # Looked up once: it queries installed package metadata.
        backend_version = self.backend_version
        documents = corpus.to_nfc().documents
        keys = [self._key(doc, backend_version) for doc in documents]
        for i, (doc, key) in enumerate(zip(documents, keys, strict=True)):
            cached = self.cache.get(key)
            spacy_doc = None
            if cached is not None:
                try:
                    (spacy_doc,) = list(DocBin().from_bytes(cached).get_docs(self.nlp.vocab))
                except Exception:
                    # Checksum-valid but unreadable (e.g. written by an incompatible spaCy):
                    # drop it and re-parse instead of failing the run.
                    _log.warning("dropping unreadable DocBin cache entry for %s", doc.id)
                    self.cache.drop(key)
                    spacy_doc = None
            if spacy_doc is not None:
                parsed.append(spacy_doc)
            else:
                parsed.append(None)
                to_parse_indices.append(i)
                to_parse_texts.append(doc.text)

        limit = self.nlp.max_length
        too_long = [
            f"{corpus.documents[i].id} ({len(text)} characters)"
            for i, text in zip(to_parse_indices, to_parse_texts, strict=True)
            if len(text) > limit
        ]
        if too_long:
            raise ValueError(
                f"text too long for spaCy, which parses at most {limit} characters per "
                f"document: {', '.join(too_long)}; split these texts into smaller files"
            )

        if to_parse_texts:
            _log.info(
                "parsing %d documents (%d cached)",
                len(to_parse_texts),
                len(corpus) - len(to_parse_texts),
            )
            for i, spacy_doc in zip(to_parse_indices, self.nlp.pipe(to_parse_texts), strict=True):
                parsed[i] = spacy_doc
                bin_ = DocBin(docs=[spacy_doc])
                self.cache.put(keys[i], bin_.to_bytes())

        # At this point, every slot has been populated either from cache or from fresh parsing.
        final_docs: list[Doc] = [d for d in parsed if d is not None]
        if len(final_docs) != len(parsed):
            raise RuntimeError("internal error: some documents were not parsed")
        return ParsedCorpus(corpus=corpus, docs=final_docs)


def extractor_pipeline(
    current: SpacyPipeline | None,
    *,
    language: str,
    spacy_model: str | None,
    cache_dir: Path | str,
) -> SpacyPipeline:
    """The pipeline a parsing feature extractor needs; ``current`` if it already fits.

    Without ``spacy_model`` the language decides model and backend (Stanza for Turkish). An
    explicit ``spacy_model`` is loaded by spaCy whatever the language, as ``bitig ingest
    --spacy-model`` does, unless it names the language's own default.
    """
    spec = LANGUAGES.get(language.lower())
    if spec is None and spacy_model is None:
        raise ValueError(
            f"no default model for language {language!r}; supported: {sorted(LANGUAGES)}. "
            f"Pass spacy_model= with a spaCy model for this language."
        )
    if spec is not None and spacy_model in (None, spec.default_model):
        model, backend = spec.default_model, spec.backend
    else:
        assert spacy_model is not None
        model, backend = spacy_model, "spacy"
    # Rebuild after set_params or for another language, so parses match the reported model.
    if (
        current is not None
        and (current.model, current.backend) == (model, backend)
        and current.cache.directory == Path(cache_dir)
    ):
        return current
    return SpacyPipeline(
        # An unregistered language has no spec to pass; the explicit model decides alone.
        language=spec.code if spec is not None else "en",
        model=model,
        backend=backend,
        cache_dir=cache_dir,
    )
