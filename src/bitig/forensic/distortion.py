"""Stamatatos (2017) text distortion for topic-invariant authorship attribution.

Distortion pre-processes text by masking *content* while preserving *style* — function
words, punctuation, and the skeleton of spacing and word lengths. Features extracted from
distorted text (character n-grams, MFW, etc.) are decoupled from topic and therefore much
more robust in cross-domain forensic settings.

Two variants (Stamatatos 2017):

- **DV-MA** (Distortion View — Multiple Asterisks): every alphanumeric character of every
  content word is replaced by ``*``. Spaces, punctuation, and function words are kept
  verbatim. Preserves word *length* — so morphological habits (how long the writer's
  typical nouns are, say) remain visible to downstream features.
- **DV-SA** (Distortion View — Single Asterisk): every content word is collapsed to a
  single ``*``. Word length is lost; only the pattern of function words and punctuation
  remains. More aggressive distortion; useful when topic is strongly confounding.

Deviations from Stamatatos (2017), which masks digits too (``#``) and keeps the k most
frequent words of a reference corpus (the BNC): bitig leaves digits as they are and keeps
the bundled function-word list of the language. The Turkish, German, Spanish and French
lists are derived from Universal Dependencies part-of-speech tags; the English list has no
recorded source.

Both variants target the *document text* — downstream feature extractors operate on the
distorted text without modification. Use :func:`distort_corpus` to produce a new Corpus,
then hand it to any bitig extractor.

References
----------
Stamatatos, E. (2017). Authorship attribution using text distortion. Proceedings of
    EACL 2017, 1138-1149.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

from bitig.corpus import Corpus, Document
from bitig.features.function_words import _RSQUO, _load_bundled_list
from bitig.plumbing.textnorm import fold_lower

DistortionMode = Literal["dv_ma", "dv_sa"]

# Match a "word" — a letter sequence, optionally followed by an apostrophe (' or \u2019) and
# another letter sequence, repeated any number of times. Keeps contractions intact: "don't",
# "you're", "it's", "let's", "we'll", "they've", "o'clock" all match as single tokens so the
# function-word lookup can preserve them verbatim. A trailing apostrophe is included for the
# elided forms on the French list ("l'", "qu'").
_APOSTROPHE_RE = re.compile("['\u2019]")
_TOKEN_RE = re.compile(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)*['\u2019]?", flags=re.UNICODE)


def _key(word: str) -> str:
    """Lookup form of ``word``: lower case, with the typographic apostrophe as "'"."""
    return fold_lower(word).replace(_RSQUO, "'")


def _load_bundled_function_words(language: str = "en") -> frozenset[str]:
    return frozenset(_key(w) for w in _load_bundled_list(language))


def _ensure_function_words(
    function_words: frozenset[str] | set[str] | list[str] | None,
    language: str = "en",
) -> frozenset[str]:
    if function_words is None:
        return _load_bundled_function_words(language)
    return frozenset(_key(w) for w in function_words)


def distort_text(
    text: str,
    *,
    mode: DistortionMode = "dv_ma",
    function_words: frozenset[str] | set[str] | list[str] | None = None,
    language: str = "en",
) -> str:
    """Apply Stamatatos distortion to a single string.

    Parameters
    ----------
    text : str
        Input text.
    mode : {"dv_ma", "dv_sa"}
        Distortion variant. ``dv_ma`` preserves word length; ``dv_sa`` collapses each
        content word to one ``*``.
    function_words : iterable of str, optional
        Words to preserve verbatim. If None, the bundled list for ``language`` is used.
    language : str
        Language code (``"en"``, ``"tr"``, ``"de"``, ``"es"``, ``"fr"``) selecting the
        bundled function-word list when ``function_words`` is None. Ignored otherwise.

    Returns
    -------
    str
        The distorted text — for DV-MA as long as the input in Unicode normal form C (composed
        accents), shorter for DV-SA. All non-word characters (spaces, punctuation, digits) are
        preserved, and so are the apostrophes of the words kept.
    """
    if mode not in ("dv_ma", "dv_sa"):
        raise ValueError(f"unknown distortion mode {mode!r}; expected dv_ma or dv_sa")
    fw = _ensure_function_words(function_words, language)

    def _mask(word: str) -> str:
        if _key(word) in fw:
            return word
        if word[-1] in ("'", _RSQUO):  # a closing quote, not part of the word
            return _mask(word[:-1]) + word[-1]
        # An elided function word before a content word ("l'homme"), as FunctionWordExtractor
        # splits it.
        mark = _APOSTROPHE_RE.search(word)
        if mark and _key(word[: mark.end()]) in fw:
            return word[: mark.end()] + _mask(word[mark.end() :])
        return "*" * len(word) if mode == "dv_ma" else "*"

    return _TOKEN_RE.sub(lambda m: _mask(m.group(0)), unicodedata.normalize("NFC", text))


def distort_corpus(
    corpus: Corpus,
    *,
    mode: DistortionMode = "dv_ma",
    function_words: frozenset[str] | set[str] | list[str] | None = None,
    language: str | None = None,
) -> Corpus:
    """Produce a new Corpus with each document's text distorted.

    Document ids and metadata are preserved unchanged; ``metadata["distortion_mode"]`` is
    set on each new Document to record how it was produced.

    Parameters
    ----------
    corpus : Corpus
    mode : {"dv_ma", "dv_sa"}
    function_words : iterable of str, optional
        Words to preserve verbatim. If None, the bundled list for ``language`` (or
        ``corpus.language`` when ``language`` is not given) is used.
    language : str, optional
        Language code overriding ``corpus.language`` for function-word selection.
    """
    lang = language if language is not None else corpus.language
    fw = _ensure_function_words(function_words, lang)
    new_docs = []
    for doc in corpus.documents:
        new_text = distort_text(doc.text, mode=mode, function_words=fw)
        new_metadata = dict(doc.metadata)
        new_metadata["distortion_mode"] = mode
        new_docs.append(Document(id=doc.id, text=new_text, metadata=new_metadata))
    return Corpus(documents=new_docs, language=corpus.language)
