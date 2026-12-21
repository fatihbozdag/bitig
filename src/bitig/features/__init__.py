"""Feature extractors producing FeatureMatrix objects."""

from bitig.features.base import BaseFeatureExtractor, FeatureMatrix
from bitig.features.dependency import DependencyBigramExtractor

# Importable without `bitig[embeddings]`; constructing one without the extra raises ImportError.
from bitig.features.embeddings import ContextualEmbeddingExtractor, SentenceEmbeddingExtractor
from bitig.features.function_words import FunctionWordExtractor
from bitig.features.lexical_diversity import LexicalDiversityExtractor
from bitig.features.mfw import MFWExtractor
from bitig.features.ngrams import CharNgramExtractor, WordNgramExtractor
from bitig.features.pos import PosNgramExtractor
from bitig.features.punctuation import PunctuationExtractor
from bitig.features.readability import ReadabilityExtractor
from bitig.features.sentence_length import SentenceLengthExtractor

__all__ = [
    "BaseFeatureExtractor",
    "CharNgramExtractor",
    "ContextualEmbeddingExtractor",
    "DependencyBigramExtractor",
    "FeatureMatrix",
    "FunctionWordExtractor",
    "LexicalDiversityExtractor",
    "MFWExtractor",
    "PosNgramExtractor",
    "PunctuationExtractor",
    "ReadabilityExtractor",
    "SentenceEmbeddingExtractor",
    "SentenceLengthExtractor",
    "WordNgramExtractor",
]
