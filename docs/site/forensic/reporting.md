# Reporting

*Use when:* you have a calibrated verification `Result` and need a forensic-styled
report: chain-of-custody metadata, an LR statement framed on the two-sided
Nordgaard et al. (2012) / ENFSI (2015) verbal scale, and an auditable HTML artefact.
*Don't use when:* you want an exploratory research figure — use the standard
reporting path in `concepts/results.md`.
*Expect:* a rendered HTML report with fixed sections: hypotheses under test, chain of
custody, per-method calibrated LR and its verbal statement, figures and parameters,
evidentiary disclaimer and provenance.

Forensic reports need more than a score — they need the **hypothesis pair** under test,
the **known and questioned** material identified, a **chain-of-custody** trail back to
source files, and the **evidential disclaimer** that the metrics are conditional on the
analysis conditions.

## build_forensic_report

*Use when:* you want a single-call path from `Result` to HTML — hands the
chain-of-custody fields, calibrated LRs and their verbal-scale statements into a
Jinja2 template.
*Don't use when:* you're producing a research paper figure — use the standard
`bitig report` CLI or the plotting helpers in `concepts/methods.md`.
*Expect:* a path to the rendered HTML file (HTML only; for a Tippett plot use
`bitig.forensic.tippett` with your own plotting, as in the PAN-CLEF tutorial).

```python
from bitig.report import build_forensic_report

build_forensic_report(
    "results/case_001",
    output="results/case_001/forensic_report.html",
    title="R v Smith — authorship analysis",
    lr_summaries={
        "general_impostors": {"log_lr": "1.34", "lr": "21.9"},
        "unmasking":          {"log_lr": "1.10", "lr": "12.6"},
    },
)
```

The values in `lr_summaries` must be calibrated likelihood ratios, for example the output
of `CalibratedScorer.predict_log_lr` for the case's own trial. A raw General Impostors
score is a win fraction and an Unmasking score is a mean classification accuracy (low = more
same-author-like); neither is an LR, so pass them through [calibration](calibration.md) first,
Unmasking as `1 - accuracy_mean`. Without calibration, report an Unmasking score only next to
the scores of known pairs of similar genre and length, and keep its `warnings`. The verbal
statement is computed from the numeric `lr` (or `10 ** log_lr`) with
`bitig.forensic.verbal_scale.lr_verbal_statement`, never typed by hand.

Each key of `lr_summaries` must equal the `method_name` saved in the result: for example
`general_impostors` for `bitig.forensic.GeneralImpostors`, or `general_imposters_<delta>`
(such as `general_imposters_cosine`) for a `verify` method of `bitig run`. A key that matches
no result raises a `UserWarning` and is left out of the report.

Template sections:

1. **Hypotheses under test** — rendered iff `hypothesis_pair`, `questioned_description`,
   or `known_description` is populated on the `Provenance`.
2. **Chain of custody** — rendered iff `acquisition_notes`, `custody_notes`, or
   `source_hashes` is populated.
3. **Per-method LR block** — rendered iff `lr_summaries` has an entry for the method. Shows
   log₁₀(LR) and LR (whichever you supplied), the two-sided verbal statement (strength and the proposition it
   supports) and the strength bands of the scale.
4. **Values, figures and params** per method (from the saved `Result` directory). Figures are
   embedded in the HTML. Long values are only named, with a pointer to `result.json`.
5. **Failed methods** — rendered iff a method directory holds an `error.txt`.
6. **Evidentiary disclaimer** — always rendered.
7. **Reproducibility provenance** — always rendered (full JSON of the `Provenance` record).

## Populating chain-of-custody

Pass the forensic fields when building your Provenance:

```python
from bitig.provenance import Provenance

provenance = Provenance.current(
    spacy_model="en_core_web_trf",
    spacy_version=spacy.__version__,
    corpus_hash=corpus.hash(),
    feature_hash=fm.provenance_hash,
    seed=42,
    resolved_config=cfg.model_dump(),
    questioned_description="Email thread seized 2026-03-15 under warrant W-2026-0815",
    known_description="15 personal emails from the suspect's Gmail, 2024-2026",
    hypothesis_pair="H1: written by the suspect; H0: written by someone other than the suspect",
    acquisition_notes="Full drive image; chain of custody intact from seizure to analysis",
    custody_notes="No modifications after acquisition. SHA-256s below match original files.",
    source_hashes={
        "questioned_1": "a1b2c3...",
        "known_1":       "d4e5f6...",
        "known_2":       "...",
    },
)
```

## HTML safety

The forensic report template is rendered with Jinja2 autoescape enabled — every
user-supplied string (custody notes, hypothesis text, source hashes) is HTML-entity
escaped. A `<script>` tag in `custody_notes` is rendered as `&lt;script&gt;`, not
executed when the HTML is opened in a browser.

## Evidentiary disclaimer

The template includes a standard disclaimer adapted from the ENFSI (2015) evaluative
reporting guideline:

> Output is intended to inform, not replace, expert forensic-linguistic judgement.
> Likelihood ratios reported here are conditional on the specific known and questioned
> material, the feature space chosen, and the calibration set used. Extrapolation to
> populations outside the calibration conditions is not warranted. Reporting follows the
> framing recommended by the European Network of Forensic Science Institutes (ENFSI 2015).

The disclaimer is always rendered; `build_forensic_report` has no option to replace it. The
text lives in `src/bitig/report/templates/forensic_lr.html.j2`.

## Verbal scale

*Use when:* you need to translate a log-LR into the plain-language descriptor
expected in a forensic report (ENFSI 2015 / Nordgaard et al. 2012).
*Don't use when:* you're reporting to a statistical audience — quote the log-LR with
its `C_llr` directly.
*Expect:* a one-line verbal statement keyed to the magnitude of the log-LR and to its
sign, which determines the supported proposition.

| \|log₁₀(LR)\| range | Verbal descriptor |
|---|---|
| 0 – 1 | weak support |
| 1 – 2 | moderate support |
| 2 – 3 | moderately strong support |
| 3 – 4 | strong support |
| 4 – 6 | very strong support |
| ≥ 6 | extremely strong support |

The scale is two-sided: LR > 1 supports the same-author proposition (Hp), LR < 1 the
different-author proposition (Hd), with the same strength for an LR and its reciprocal.
It is defined once, in `bitig.forensic.verbal_scale.LR_LADDER`; reports render it from there.

## Reference

::: bitig.report.render.build_forensic_report

::: bitig.provenance.Provenance
    options:
      members:
        - current
        - from_dict
        - to_dict
        - has_forensic_metadata
