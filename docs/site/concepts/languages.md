# Languages

bitig ships with first-class support for five languages: **English**, **Turkish**, **German**,
**Spanish**, and **French**. Each language has bundled function-word lists, native readability
formulas, and unit-tested language resources (Turkish also has an end-to-end parsing test).

## Supported languages

| Code | Name    | Backend         | Default model            | Readability                             |
|------|---------|-----------------|--------------------------|------------------------------------------|
| en   | English | native spaCy    | `en_core_web_trf`        | Flesch, Flesch-Kincaid, Gunning Fog, Coleman-Liau, ARI, SMOG |
| tr   | Turkish | `spacy-stanza`  | Stanza `tr` (IMST)       | Ateşman, Bezirci-Yılmaz                  |
| de   | German  | native spaCy    | `de_dep_news_trf`        | Flesch-Amstad, Wiener Sachtextformel     |
| es   | Spanish | native spaCy    | `es_dep_news_trf`        | Fernández-Huerta, Szigriszt-Pazos        |
| fr   | French  | native spaCy    | `fr_dep_news_trf`        | Kandel-Moles, LIX                        |

## How the registry works

Every language-dependent site in bitig (preprocess pipeline, function-word loading, readability
index selection, embedding model defaults) reads from the central `LANGUAGES` registry. Unknown
codes fail fast with a helpful error listing the supported set.

```python
from bitig import LANGUAGES, get_language

spec = get_language("tr")
print(spec.backend)                       # 'spacy_stanza'
print(spec.default_model)                 # 'tr'
print(spec.readability_indices)           # ('atesman', 'bezirci_yilmaz')
print(spec.contextual_embedding_default)  # 'dbmdz/bert-base-turkish-cased'
```

`LanguageSpec` is a frozen dataclass, so specs are safe to share across threads and processes.

## Declaring language in a study

A study declares its language once in `study.yaml`. The value is validated at config-load time
against the registry; typos fail before any parsing happens.

```yaml
# study.yaml
preprocess:
  language: tr
```

`preprocess.spacy` (model, backend, device, exclude) is accepted but not used yet, because
`bitig run` parses nothing; see the [study.yaml schema](../reference/config.md#preprocess).

A Forensic Lab case has no language field and runs as English unless you set it by hand; see
[Language](../forensic/case-workflow.md#language) in the Case workflow.

From the CLI, pass `--language` to `bitig init` or `bitig ingest`:

```bash
bitig init mystudy --language tr
bitig ingest corpus/ --language tr --metadata corpus/metadata.tsv
```

`bitig ingest` loads the language's default model and backend from the table above unless you
pass `--spacy-model`, which is always loaded by spaCy. The Python extractors that parse
(`PosNgramExtractor`, `DependencyBigramExtractor`, `SentenceLengthExtractor`) load the default model
and backend of the corpus language. `language=` overrides that language, and `spacy_model=` names
another spaCy model. A language that is not in the table needs `spacy_model=`. A plain list of
documents carries no language and is parsed as English unless you pass `language=`.

A default model that is not installed raises an error that names the install command.

`bitig info` prints the configured language when a `study.yaml` sits in the current
directory, so you can sanity-check the active pipeline at a glance.

## Turkish prerequisites

Turkish is the one language that does not currently ship as a native spaCy pipeline. bitig
routes it through [Stanza](https://stanfordnlp.github.io/stanza/) via
[`spacy-stanza`](https://github.com/explosion/spacy-stanza), which still returns native spaCy
`Doc` objects.

```bash
uv pip install 'bitig[turkish]'
python -c "import stanza; stanza.download('tr')"
```

The Stanza Turkish model is about 340 MB to download and takes about 700 MB on disk. After that,
these routes use Stanza on their own: `bitig ingest --language tr`, which caches the parses;
`SpacyPipeline(language="tr")` in Python, which returns them; and the POS, dependency and
sentence-length extractors on a corpus whose language is `tr`.

## Function words

Per-language function-word lists live under
`src/bitig/resources/languages/<code>/function_words.txt`. The non-English lists were derived
from Universal Dependencies closed-class tokens (ADP / CCONJ / DET / PRON / SCONJ / PART /
AUX), filtered to the most frequent forms, and then edited by hand; the header of each file says
what was changed. The main addition is contractions such as German *im*, Spanish *del* and French
*au*, which the treebanks split into their parts. From the Turkish list, the suffixes and copula
fragments that this splitting produces (such as *di*, *dır*, *tim*) were removed, and *mü* was added
next to *mi*, *mı* and *mu*. The lists hold 151 (tr), 205 (de), 202 (es) and
193 (fr) words. To regenerate a list, download the UD treebank first, then run the script. It
overwrites the file, so the edits made by hand are lost:

```bash
python scripts/regenerate_function_words.py --lang tr \
    --treebank path/to/UD_Turkish-BOUN \
    --out src/bitig/resources/languages/tr/function_words.txt
```

The script exits with an error if the treebank folder holds no `.conllu` files or no closed-class
tokens.

The English list (188 words) has no recorded source. It lacks common function words such as *upon*,
*may*, *might*, *one* and *also*;
[Features](features.md#functionwordextractor) shows how to add them.

## Readability formulas

Each non-English language ships at least two native readability indices, implemented in
`bitig.languages.readability_<code>`:

- **Turkish (tr):** Ateşman (1997), Bezirci-Yılmaz (2010)
- **German (de):** Flesch-Amstad (1978), Wiener Sachtextformel (Bamberger & Vanecek, 1984)
- **Spanish (es):** Fernández-Huerta (1959), Szigriszt-Pazos (1993)
- **French (fr):** Kandel-Moles (1958), LIX (Björnsson, 1968)

German and French syllables are counted as vowel nuclei (`bitig.languages._syllables`), not
as hyphenation points, which undercount words such as *Abend* or *école*. The *u* of *qu* is
silent. French counts are spoken syllables: a final *-e* is mute, and *iè* and *ié* are one syllable
(*pièce*, *société* has three) except after a consonant + *r* or *l* (*prière*, *oublié*). These
French spellings are miscounted by one: *ie* and *io* in two syllables (*client*, *ouvrier*,
*naîtrions*), verb endings in *-ent*, *-ille* after *eu*, *ou* or *ie* (*feuille*, *vieille*),
*-euil*, *-ueil* and *œil* (*fauteuil*, *accueil*), *y* between vowels (*voyage*), *yeux* and
*août*. English indices come from `textstat` and need NLTK's cmudict, which bitig never downloads
on its own (`python -m nltk.downloader cmudict`).

Spanish syllables follow the spelling rules: vowels in hiatus count separately (*día*, *país*,
*leer* have two), the *u* of *que, qui, gue, gui* is silent, and *y* counts as a vowel unless one
follows it. An *h* always separates vowels, so *prohibir* counts three syllables instead of two.
Turkish counts one syllable per vowel, including *â*, *î* and *û* (*hâlâ* has two).

Bezirci-Yılmaz uses the average number of words with 3, 4, 5 and 6 or more syllables **per
sentence**. The authors read it as a school grade: higher means harder, and the average text in
their paper scores about 9.

A sentence is a stretch between `.`, `!`, `?` or `…` that contains a word, so a closing quotation
mark or a number on its own does not count. English sentences are counted by `textstat`, which also
leaves out sentences of one or two words. Scores do not depend on whether accents are stored
composed (NFC) or decomposed (NFD).

When a study declares `type: readability`, the extractor uses the language's default indices
(`LanguageSpec.readability_indices`) unless its `indices` argument names others. For English
the defaults are Flesch, Flesch-Kincaid and Gunning Fog.

## Adding a sixth language

1. Add a `LanguageSpec` entry to `bitig.languages.registry.REGISTRY`.
2. Create `src/bitig/resources/languages/<code>/function_words.txt` (run
   `scripts/regenerate_function_words.py` on a downloaded UD treebank for the language).
3. If native readability formulas exist for the language, write them in
   `bitig.languages.readability_<code>` and register them in
   `bitig.features.readability._INDEX_REGISTRY`.
4. Add unit tests under `tests/languages/` and at least one integration test.
5. Add a tutorial page under `docs/site/tutorials/`.

See the multi-language support spec under `docs/superpowers/specs/` for the full design
rationale.
