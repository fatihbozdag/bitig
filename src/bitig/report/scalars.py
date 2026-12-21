"""Shared Findings/report scalar derivation + run-result loading.

One implementation used by BOTH the GUI Findings step
(:mod:`bitig.gui.pages.case._helpers`) and the report renderer
(:mod:`bitig.report.case_report`). They previously carried divergent copies of
the latest-result loader and the headline-scalar logic; the copies drifted,
which is how the verbal-rung bug (audit P1.11) shipped. This module is the
single source. It has no GUI dependency, so the report layer can import it
without pulling in NiceGUI.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from bitig.cases import Case
from bitig.forensic.verbal_scale import MAX_ABS_LOG_LR, lr_from_values
from bitig.provenance import Provenance
from bitig.result import Result


def fmt_scalar(value: Any) -> str:
    """Compact numeric formatter — 3 sig figs, scientific for huge/tiny LRs."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(x):
        return "—"
    if x == 0:
        return "0"
    if abs(x) >= 1e4 or abs(x) < 1e-3:
        return f"{x:.2e}"
    return f"{x:.3g}"


def fmt_lr(values: dict[str, Any]) -> str | None:
    """The LR of a ``Result.values`` for display, or ``None`` without one.

    A ``log_lr`` too large for a float LR is shown as a power of ten: the
    clamped number that :func:`lr_from_values` returns for it is not the LR.
    """
    lr = lr_from_values(values)
    if lr is None:
        return None
    if lr_from_values({"lr": values.get("lr")}) is None:  # derived from log_lr
        log_lr = float(values["log_lr"])
        if abs(log_lr) > MAX_ABS_LOG_LR:
            return f"10^{log_lr:g}"
    return fmt_scalar(lr)


def _latest_method_dirs(case: Case) -> list[Path]:
    """The method directories of the latest run, sorted by name."""
    if case.record.latest_run is None:
        return []
    run_dir = case.runs_dir / case.record.latest_run
    if not run_dir.is_dir():
        return []
    return sorted(p for p in run_dir.iterdir() if p.is_dir())


def _load_result(path: Path) -> Result | None:
    try:
        return Result.from_json(path)
    except Exception:
        return None


def is_verification(result: Result) -> bool:
    """True for a General Impostors result, by the names its two implementations save."""
    return result.method_name.startswith(("general_imposters", "general_impostors"))


def latest_result_path(case: Case) -> Path | None:
    """Path to the latest run's headline ``result.json``.

    ``bitig.runner`` writes ``runs/<run_id>/<method_id>/result.json`` (no
    top-level result.json). A forensic case reports its ``verify`` method,
    chosen by kind from the study rather than by directory name (audit
    2026-09-26 N-P1.9). When that method produced nothing the answer is
    ``None``: another method's result is not a verification. A research case
    uses the first method dir (sorted).
    """
    method_dirs = _latest_method_dirs(case)
    if case.record.mode == "forensic":
        try:
            methods = case.resolved_study_dict().get("methods") or []
        except Exception:
            methods = []
        for method in methods:
            if isinstance(method, dict) and method.get("kind") == "verify":
                for method_dir in method_dirs:
                    candidate = method_dir / "result.json"
                    if method_dir.name == str(method.get("id")) and candidate.is_file():
                        return candidate
    for method_dir in method_dirs:
        candidate = method_dir / "result.json"
        if not candidate.is_file():
            continue
        if case.record.mode == "forensic":
            # The study may have been changed since the run (a draft report).
            result = _load_result(candidate)
            if result is None or not is_verification(result):
                continue
        return candidate
    return None


def load_latest_result(case: Case) -> Result | None:
    """Load the latest run's Result, or ``None`` (malformed/mid-run → None)."""
    path = latest_result_path(case)
    return _load_result(path) if path is not None else None


def has_readable_results(case: Case) -> bool:
    """True iff the latest run has at least one ``result.json`` and all of them load."""
    paths = [d / "result.json" for d in _latest_method_dirs(case)]
    paths = [p for p in paths if p.is_file()]
    return bool(paths) and all(_load_result(p) is not None for p in paths)


def other_methods(case: Case) -> tuple[list[str], list[str]]:
    """What the latest run holds besides the headline result.

    Returns ``(others, failed)``: the methods with a result of their own as
    ``"id (method name)"``, and the ids of those that ended with an error.
    """
    headline = latest_result_path(case)
    others: list[str] = []
    failed: list[str] = []
    for method_dir in _latest_method_dirs(case):
        path = method_dir / "result.json"
        if path.is_file() and path != headline:
            try:
                name = json.loads(path.read_text(encoding="utf-8"))["method_name"]
            except (OSError, ValueError, KeyError, TypeError):
                name = "unreadable result"
            others.append(f"{method_dir.name} ({name})")
        if (method_dir / "error.txt").is_file():
            failed.append(method_dir.name)
    return others, failed


def any_provenance(case: Case) -> Provenance | None:
    """Provenance of the first readable result in the latest run.

    Corpus hash, seed and versions are the same for every method of a run.
    """
    for method_dir in _latest_method_dirs(case):
        result = _load_result(method_dir / "result.json")
        if result is not None and result.provenance is not None:
            return result.provenance
    return None


def nearest_candidates(result: Result) -> list[tuple[str, str]]:
    """``(document id, candidate)`` per attributed document of a delta / bayesian result.

    Delta saves these for the documents without a label only; the bayesian
    method saves a prediction for every document.
    """
    v = result.values
    if result.method_name.startswith("delta"):
        attributions = v.get("attributions")
        if isinstance(attributions, dict):
            return [(str(doc), str(who)) for doc, who in sorted(attributions.items())]
    elif result.method_name.startswith("bayesian"):
        docs, preds = v.get("document_ids"), v.get("predictions")
        if docs is not None and preds is not None and len(docs) == len(preds):
            return [(str(doc), str(who)) for doc, who in zip(docs, preds, strict=True)]
    return []


def zeta_top_words(result: Result, method_dir: Path) -> list[tuple[str, list[tuple[str, float]]]]:
    """``(group, [(word, zeta), ...])`` for both groups of a zeta result.

    The words are in the tables saved beside ``result.json``, which
    ``Result.from_json`` does not load. A missing or empty table gives no words.
    """
    if not result.method_name.startswith("Zeta"):
        return []
    out: list[tuple[str, list[tuple[str, float]]]] = []
    for i, key in enumerate(("group_a", "group_b")):
        words: list[tuple[str, float]] = []
        try:
            table = pd.read_parquet(method_dir / f"table_{i}.parquet")
            words = [(str(w), float(z)) for w, z in zip(table["word"], table["zeta"], strict=True)]
        except (OSError, ValueError, KeyError):
            pass
        out.append((str(result.values.get(key)), words))
    return out


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def gi_scores(values: dict[str, Any]) -> list[tuple[str, float]]:
    """Per-questioned-document General Impostors scores as ``(doc_id, score)``.

    ``GeneralImposters`` keys ``scores`` by target document id. Each score is
    the candidate's win-fraction in [0, 1] — NOT a likelihood ratio; callers
    must label it honestly and never feed it to the LR verbal ladder (P1.10).
    """
    scores = values.get("scores")
    if not isinstance(scores, dict):
        return []
    return [(str(k), float(v)) for k, v in sorted(scores.items()) if _is_number(v)]


def gi_score(values: dict[str, Any]) -> float | None:
    """The single GI score when exactly one document was verified, else ``None``.

    Several questioned documents are never collapsed into one number: taking
    the maximum overstated the evidence (audit 2026-09-26 N-P1.9).
    """
    rows = gi_scores(values)
    return rows[0][1] if len(rows) == 1 else None


def headline_scalars(case: Case, result: Result | None) -> list[tuple[str, str, bool]]:
    """Headline scalar row as ``(label, value, is_primary)`` (spec §5.4).

    Forensic mode surfaces LR / AUC / c@1 / C_llr when a calibrated LR exists;
    otherwise the General Impostors verification score (labelled "GI score",
    never the candidate's name — audit P1.10a). Research mode surfaces
    method-appropriate scalars. Always returns at least one entry.
    """
    if result is None:
        if case.record.latest_run is None:
            return [("status", "no run yet", True)]
        if case.record.mode == "forensic":
            return [("status", "no verification result", True)]
        return [("status", "no readable result", True)]

    v = result.values
    if case.record.mode == "forensic":
        return _forensic_scalars(v)
    return _research_scalars(result.method_name, v)


def _forensic_scalars(v: dict[str, Any]) -> list[tuple[str, str, bool]]:
    out: list[tuple[str, str, bool]] = []
    lr = fmt_lr(v)
    if lr is not None:
        out.append(("LR", lr, True))
    for key, label in (("auc", "AUC"), ("c_at_1", "c@1"), ("cllr", "C_llr")):
        if key in v:
            out.append((label, fmt_scalar(v[key]), False))
    if out:
        return out
    # No calibrated LR — surface the GI verification score, never a name/string,
    # and never an aggregate over several questioned documents.
    rows = gi_scores(v)
    if rows:
        chance = v.get("chance")
        chance_cell = [("chance level", fmt_scalar(chance), False)] if _is_number(chance) else []
        if len(rows) == 1:
            return [("GI score", fmt_scalar(rows[0][1]), True), *chance_cell]
        return [("GI score", f"{len(rows)} documents — see per-document table", True), *chance_cell]
    return [("status", "no scalar result", True)]


def _research_scalars(method: str, v: dict[str, Any]) -> list[tuple[str, str, bool]]:
    if method == "pca":
        evr = v.get("explained_variance_ratio")
        if evr is not None and hasattr(evr, "__len__") and len(evr) >= 1:
            scalars = [("PC1 var", fmt_scalar(evr[0]), True)]
            if len(evr) >= 2:
                scalars.append(("PC2 var", fmt_scalar(evr[1]), False))
                scalars.append(("cum.", fmt_scalar(sum(evr[:2])), False))
            return scalars
    # The runner names these classify_<estimator> and bayesian_authorship; exact
    # matching never fired (audit 2026-09-26 P3).
    if method.startswith("classify") or method == "classification":
        out: list[tuple[str, str, bool]] = []
        for key, label in (("accuracy", "CV accuracy"), ("macro_f1", "macro-F1"), ("ece", "ECE")):
            if key in v:
                out.append((label, fmt_scalar(v[key]), not out))
        if out:
            return out
    if method.startswith(("bayesian", "bayes")):
        if "resubstitution_accuracy" in v:
            accuracy = fmt_scalar(v["resubstitution_accuracy"])
            return [("resubstitution accuracy (in-sample)", accuracy, True)]
        if "posterior_mode" in v:
            return [("posterior mode", str(v["posterior_mode"]), True)]
    return [("method", method, True)]


__all__ = [
    "any_provenance",
    "fmt_lr",
    "fmt_scalar",
    "gi_score",
    "gi_scores",
    "has_readable_results",
    "headline_scalars",
    "is_verification",
    "latest_result_path",
    "load_latest_result",
    "nearest_candidates",
    "other_methods",
    "zeta_top_words",
]
