"""Build an HTML or Markdown report from a directory containing saved Result artefacts."""

from __future__ import annotations

import base64
import json
import os
import warnings
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from jinja2 import Environment

from bitig._version import __version__
from bitig.forensic.verbal_scale import ladder_rows, lr_from_values, lr_verbal_statement

Format = Literal["html", "md"]

_TEMPLATE_PKG = "bitig.report.templates"


def build_report(
    result_dir: str | Path,
    *,
    output: str | Path,
    format: Format = "html",
    title: str = "bitig study",
    corpus_summary: dict[str, Any] | None = None,
) -> Path:
    """Assemble `result.json` + figures in `result_dir` into a single HTML/MD file at `output`.

    `result_dir` may be either a single Result directory (one method) or a parent directory
    containing per-method subdirectories (produced by `bitig run`). HTML output embeds the
    figures; Markdown links to them relative to `output`. Methods that failed are listed.
    """
    result_dir = Path(result_dir)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    results = list(_collect_results(result_dir, link_from=output if format == "md" else None))
    provenance = _first_provenance(results) or {}

    template_name = f"report.{format}.j2"
    env = Environment(
        keep_trailing_newline=True,
        # Autoescape every template variable when the output target is HTML, so
        # user-supplied strings (titles, corpus_summary values, config blobs) cannot
        # inject script content. Markdown output is plain text; no HTML escaping.
        autoescape=(format == "html"),
    )
    template = env.from_string(
        (resources.files(_TEMPLATE_PKG) / template_name).read_text(encoding="utf-8")
    )

    rendered = template.render(
        title=title,
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        bitig_version=__version__,
        corpus_summary=corpus_summary,
        resolved_config=json.dumps(provenance.get("resolved_config", {}), indent=2),
        results=results,
        failed=_failed_methods(result_dir),
        provenance=json.dumps(provenance, indent=2, default=str),
    )
    output.write_text(rendered, encoding="utf-8")
    return output


def result_dirs(result_dir: Path) -> list[Path]:
    """`result_dir` itself if it holds a `result.json`, else its subdirectories that do."""
    if (result_dir / "result.json").is_file():
        return [result_dir]
    return sorted(p.parent for p in result_dir.glob("*/result.json") if p.is_file())


def _collect_results(result_dir: Path, *, link_from: Path | None = None) -> Any:
    for sub in result_dirs(result_dir):
        yield _load_one(sub, link_from=link_from)


def _failed_methods(result_dir: Path) -> list[tuple[str, str]]:
    """`(method id, last line of error.txt)` for each method that ended with an error."""
    failed: list[tuple[str, str]] = []
    for err in [result_dir / "error.txt", *sorted(result_dir.glob("*/error.txt"))]:
        if err.is_file():
            lines = err.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            failed.append((err.parent.name, lines[-1] if lines else "error"))
    return failed


def _load_one(result_subdir: Path, *, link_from: Path | None = None) -> dict[str, Any]:
    """Template data of one result; figures are embedded unless `link_from` (the output) is given."""
    data = json.loads((result_subdir / "result.json").read_text(encoding="utf-8"))
    pngs = sorted(result_subdir.glob("*.png"))
    if link_from is None:
        figures = [_data_uri(p) for p in pngs]
    else:
        figures = [_relative_link(p, link_from.parent) for p in pngs]
    values, value_tables, omitted = _displayable_values(data.get("values") or {})
    return {
        "method_name": data.get("method_name", "unknown"),
        "params": json.dumps(data.get("params", {}), indent=2),
        "figures": figures,
        "values": values,
        "value_tables": value_tables,
        "values_omitted": omitted,
        "provenance": data.get("provenance"),
    }


def _data_uri(png: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")


def _relative_link(path: Path, start: Path) -> str:
    try:
        relative = os.path.relpath(path.resolve(), start.resolve())
    except ValueError:  # Windows: different drives have no relative path
        return path.resolve().as_uri()
    return quote(Path(relative).as_posix())


# Larger values (document lists, linkage matrices, trees) stay in result.json.
_MAX_TABLE_ROWS = 50
_MAX_LIST_ITEMS = 20
_MAX_TEXT = 200


def _cell(value: Any) -> str | None:
    """Text of a single number, flag or short string; `None` for anything else."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str) and len(value) <= _MAX_TEXT:
        return " ".join(value.split())
    return None


def _displayable_values(
    values: dict[str, Any],
) -> tuple[list[tuple[str, str]], list[tuple[str, list[tuple[str, str]]]], list[str]]:
    """Split the `values` of a `result.json` into scalars, short tables and omitted names."""
    scalars: list[tuple[str, str]] = []
    tables: list[tuple[str, list[tuple[str, str]]]] = []
    omitted: list[str] = []
    for name, value in values.items():
        if value is None:
            continue
        if isinstance(value, dict) and "__ndarray__" in value:
            value = value["__ndarray__"]
        text = _cell(value)
        if isinstance(value, list) and 0 < len(value) <= _MAX_LIST_ITEMS:
            cells = [_cell(v) for v in value]
            if all(c is not None for c in cells):
                text = ", ".join(str(c) for c in cells)
        if text is not None:
            scalars.append((name, text))
            continue
        if isinstance(value, dict) and 0 < len(value) <= _MAX_TABLE_ROWS:
            rows = [(str(k), _cell(v)) for k, v in value.items()]
            if all(c is not None for _, c in rows):
                tables.append((name, [(k, str(c)) for k, c in rows]))
                continue
        if value not in ([], {}):
            omitted.append(name)
    return scalars, tables, omitted


def _first_provenance(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    for r in results:
        if r.get("provenance"):
            return r["provenance"]  # type: ignore[no-any-return]
    return None


def _summary_lr(summary: dict[str, Any]) -> float | None:
    """Numeric LR from an ``lr_summaries`` entry (numbers or numeric strings)."""
    numeric: dict[str, float] = {}
    for key in ("lr", "log_lr"):
        try:
            numeric[key] = float(summary[key])
        except (KeyError, TypeError, ValueError):
            continue
    return lr_from_values(numeric)


def build_forensic_report(
    result_dir: str | Path,
    *,
    output: str | Path,
    title: str = "bitig forensic report",
    lr_summaries: dict[str, dict[str, str]] | None = None,
) -> Path:
    """Render a forensic-styled report with known/questioned framing, LR output, and a
    chain-of-custody block.

    The forensic fields (``hypothesis_pair``, ``questioned_description``, ``known_description``,
    ``acquisition_notes``, ``custody_notes``, ``source_hashes``) are read from the
    ``provenance`` of the first Result in ``result_dir``. Populate them when calling
    ``Provenance.current`` from your verification pipeline.

    Parameters
    ----------
    result_dir : path
        A Result directory or a parent directory of per-method Result subdirectories.
    output : path
        Output HTML path.
    title : str
    lr_summaries : dict, optional
        Per-method LR summaries, e.g.,
        ``{"general_impostors": {"log_lr": "1.34", "lr": "21.9"}}``. Each key must equal the
        ``method_name`` saved in the result: ``"general_impostors"`` for
        :class:`bitig.forensic.GeneralImpostors`, ``"general_imposters_<delta>"`` (e.g.
        ``"general_imposters_cosine"``) for a ``verify`` method of ``bitig run``. A key that
        matches no result is reported with a :class:`UserWarning`. The summaries render under
        the relevant method section. If None, no LR block is drawn per method.
    """
    result_dir = Path(result_dir)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    results = list(_collect_results(result_dir))
    provenance = _first_provenance(results) or {}

    if lr_summaries:
        names = {r["method_name"] for r in results}
        unmatched = sorted(set(lr_summaries) - names)
        if unmatched:
            warnings.warn(
                f"lr_summaries key(s) {unmatched} match no result and are not in the report; "
                f"method names in {result_dir}: {sorted(names)}",
                UserWarning,
                stacklevel=2,
            )
        for r in results:
            summary = lr_summaries.get(r["method_name"])
            if summary:
                r["lr_summary"] = summary
                # The statement is computed from the numeric LR with the package's
                # one verbal scale (audit 2026-09-26 N-P1.12), never hand-written.
                lr = _summary_lr(summary)
                r["lr_statement"] = lr_verbal_statement(lr) if lr is not None else None

    env = Environment(keep_trailing_newline=True, autoescape=True)
    template = env.from_string(
        (resources.files(_TEMPLATE_PKG) / "forensic_lr.html.j2").read_text(encoding="utf-8")
    )
    rendered = template.render(
        title=title,
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        bitig_version=__version__,
        hypothesis_pair=provenance.get("hypothesis_pair"),
        questioned_description=provenance.get("questioned_description"),
        known_description=provenance.get("known_description"),
        acquisition_notes=provenance.get("acquisition_notes"),
        custody_notes=provenance.get("custody_notes"),
        source_hashes=provenance.get("source_hashes") or {},
        results=results,
        failed=_failed_methods(result_dir),
        ladder_rows=ladder_rows(),
        provenance=json.dumps(provenance, indent=2, default=str),
    )
    output.write_text(rendered, encoding="utf-8")
    return output
