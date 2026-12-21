"""Pure helpers for the Case GUI — no NiceGUI imports.

The scalar derivation, result loading and LR verbal-scale logic now live in
shared, GUI-free modules (:mod:`bitig.report.scalars`,
:mod:`bitig.forensic.verbal_scale`) so the GUI Findings step and the report
renderer share ONE implementation (audit P1.11 + dedup). This module re-exports
them (plus a couple of GUI-only helpers) so existing imports keep working.
"""

from __future__ import annotations

from pathlib import Path

from bitig.cases import Case, CaseError, _validate_case_id
from bitig.forensic.verbal_scale import LR_LADDER, lr_verbal_rung
from bitig.gui.state import get_state
from bitig.report.scalars import headline_scalars as _headline_scalars
from bitig.report.scalars import latest_result_path, load_latest_result
from bitig.result import Result

__all__ = [
    "LR_LADDER",
    "OUTDATED_RUN",
    "headline_scalars",
    "latest_result_path",
    "latest_run_is_current",
    "load_latest_result",
    "lr_verbal_rung",
    "resolve_case",
    "short_hash",
]


OUTDATED_RUN = (
    "These results are from an earlier state of this case: evidence, settings or the custody "
    "log changed after the run. Re-run the analysis."
)


def resolve_case(case_id: str, cases_dir: Path | None = None) -> Case | None:
    """Return the Case for ``case_id`` under the GUI's cases_dir, or None."""
    state = get_state()
    root = cases_dir if cases_dir is not None else state.cases_dir
    try:
        _validate_case_id(case_id)  # reject traversal ids from URL params (P1.3)
        return Case.load(root / case_id)
    except (CaseError, KeyError, TypeError, ValueError, OSError):  # as scan_cases
        return None


def latest_run_is_current(case: Case) -> bool | None:
    """Whether the latest run was computed on the case as it is now.

    ``None`` when there is nothing to compare: no run yet, or a signed case
    whose run was recorded before case states were stored.
    """
    r = case.record
    if r.latest_run is None or (r.signed and r.latest_run_state_hash is None):
        return None
    return r.latest_run_state_hash == case._case_state_hash()


def short_hash(h: str, n: int = 12) -> str:
    """First ``n`` characters of a hash, with an ellipsis suffix."""
    return f"{h[:n]}…" if h else "—"


def headline_scalars(case: Case, result: Result | None) -> list[tuple[str, str]]:
    """Findings headline row as ``(label, value)`` pairs (GUI view drops the
    is_primary flag the shared helper returns; the first entry is primary)."""
    return [(label, value) for label, value, _primary in _headline_scalars(case, result)]
