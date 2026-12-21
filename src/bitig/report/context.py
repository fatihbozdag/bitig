"""Pydantic ReportContext model — input to the case-report Jinja templates.

The two layouts (forensic vs research, spec §5.5) share most fields and
diverge in a few mode-specific ones. Keeping the model unified means
``build_case_report`` only varies the template path, not the rendering
pipeline. Optional fields stay ``None`` when the active layout doesn't
need them — templates check ``{% if field %}`` rather than introspecting
on ``mode``.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

# Import the canonical Literals rather than re-declaring them (audit P3): a
# silent divergence between these and the source-of-truth definitions would
# pass mypy but corrupt the report model.
from bitig.cases import EvidenceRole
from bitig.recipes import Mode

_STRICT = ConfigDict(extra="forbid")


class HeadlineScalar(BaseModel):
    """One row in the headline scalar strip (spec §5.4 / §5.5)."""

    model_config = _STRICT
    label: str
    value: str
    is_primary: bool = False


class ChainOfCustodyEntry(BaseModel):
    """One row of the chain-of-custody table."""

    model_config = _STRICT
    role: EvidenceRole
    label: str  # filename for questioned/known, corpus_id for control
    tokens: int | None = None
    sha256: str | None = None
    n_docs: int | None = None  # control corpus only


class CustodyLogEntry(BaseModel):
    """One re-acknowledged evidence change (``Case.reacknowledge_evidence``)."""

    at: str
    by: str
    path: str
    old_sha256: str
    new_sha256: str
    reason: str


class ProvenanceFooter(BaseModel):
    """Provenance row at the bottom of every report (spec §5.5a footer)."""

    model_config = _STRICT
    corpus_hash: str
    feature_hash: str | None = None
    study_hash: str
    seed: int
    bitig_version: str
    spacy_model: str


class ReportContext(BaseModel):
    """Everything the forensic/research Jinja templates render."""

    model_config = _STRICT

    # ---- common ----
    mode: Mode
    title: str
    case_id: str
    examiner: str
    date_iso: str
    bitig_version: str
    case_state_hash: str

    headline_scalars: list[HeadlineScalar] = Field(default_factory=list)
    figures: list[str] = Field(default_factory=list)
    chain_of_custody: list[ChainOfCustodyEntry] = Field(default_factory=list)
    custody_log: list[CustodyLogEntry] = Field(default_factory=list)
    forked_from: str | None = None  # one-line description of the parent case
    provenance: ProvenanceFooter | None = None
    # Drafts only: set when the results do not belong to the current case state.
    stale_run_note: str | None = None
    # Methods of the run that the report does not describe, and failed ones.
    run_notes: list[str] = Field(default_factory=list)

    signed: bool = False
    signed_at: str | None = None
    signed_by: str | None = None

    # ---- forensic-only ----
    hypothesis_p: str | None = None
    hypothesis_d: str | None = None
    lr_value: str | None = None  # formatted LR for display; None when no calibrated LR
    lr_verbal_rung: str | None = None  # strength rung (raw LR float), highlights the ladder
    lr_statement: str | None = None  # full two-sided statement incl. which proposition
    lr_ladder_rows: list[tuple[str, str, str]] = Field(default_factory=list)
    method_paragraph: str | None = None
    # General Impostors result when no calibrated LR exists (N-P1.8 / N-P1.9):
    # one (document id, score) row per questioned document, never aggregated.
    verification_question: str | None = None
    gi_rows: list[tuple[str, str]] = Field(default_factory=list)
    gi_chance: str | None = None

    # ---- research-only ----
    research_question: str | None = None
    hypothesis: str | None = None
    methods_paragraph: str | None = None
    data_availability: str | None = None
    # Delta / bayesian: (document, registered role, candidate) rows.
    candidate_rows: list[tuple[str, str, str]] = Field(default_factory=list)
    candidate_note: str | None = None
    # Zeta: (group, [(word, zeta), ...]) for both groups.
    zeta_words: list[tuple[str, list[tuple[str, str]]]] = Field(default_factory=list)


__all__ = [
    "ChainOfCustodyEntry",
    "HeadlineScalar",
    "Mode",
    "ProvenanceFooter",
    "ReportContext",
]
