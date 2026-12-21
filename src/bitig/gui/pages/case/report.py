"""``/case/{case_id}/report`` — Step 5 of the Forensic Lab flow (spec §5.5).

Two layouts, picked by ``case.mode``: forensic (LR + verbal scale +
hypotheses + chain of custody) or research (research question + headline
result + methods + data availability). Both share the toolbar with
**Export PDF** and **Sign & lock**.

The body is an on-screen summary; the exported and sealed documents are
rendered by :mod:`bitig.report.case_report`.
"""

from __future__ import annotations

from datetime import UTC, datetime

from nicegui import ui

from bitig.cases import Case, CaseError
from bitig.forensic.verbal_scale import (
    ladder_rows,
    lr_from_values,
    lr_verbal_rung,
    lr_verbal_statement,
)
from bitig.gui.background import io_bound
from bitig.gui.case_layout import case_shell, render_banner
from bitig.gui.pages.case._helpers import (
    OUTDATED_RUN,
    headline_scalars,
    latest_run_is_current,
    load_latest_result,
    resolve_case,
    short_hash,
)
from bitig.report.case_report import (
    ReportRendererError,
    _fork_note,
    build_case_report,
    forensic_method_paragraph,
)
from bitig.report.scalars import fmt_scalar, gi_scores


@ui.page("/case/{case_id}/report")
def case_report_page(case_id: str) -> None:
    case = resolve_case(case_id)
    if case is None:
        ui.label(f"Case not found: {case_id}").classes("p-6")
        return

    with case_shell(case, "report"):
        _render_toolbar(case)
        if latest_run_is_current(case) is False:
            render_banner(OUTDATED_RUN)
        with (
            ui.column().classes("w-full bitig-report-surface p-8 gap-4").style("min-height: 600px;")
        ):
            if case.record.mode == "forensic":
                _render_forensic_body(case)
            else:
                _render_research_body(case)


def _render_toolbar(case: Case) -> None:
    with ui.row().classes("w-full bitig-panel px-4 py-2 items-center gap-3"):
        if case.record.signed:
            ui.label("● SIGNED").classes("bitig-ok bitig-mono text-sm")
            ui.label(f"@ {case.record.signed_at} by {case.record.signed_by}").classes(
                "bitig-mono bitig-muted text-xs"
            )
        else:
            ui.label("▎ draft · not signed").classes("bitig-mono bitig-muted text-sm")

        ui.space()

        if case.record.signed:
            ui.button("Verify seal", icon="verified", on_click=lambda: _verify_seal(case)).props(
                "outline color=white"
            )
        export_btn = ui.button("Export PDF", icon="picture_as_pdf").props("outline color=white")
        sign_btn = ui.button("Sign & lock", icon="lock", on_click=lambda: _sign(case)).props(
            "color=amber"
        )
        sign_btn.set_enabled(not case.record.signed)

        async def export() -> None:
            # Signing during an export would change the case under the renderer.
            export_btn.set_enabled(False)
            sign_btn.set_enabled(False)
            try:
                await _export_pdf(case, export_btn)
            finally:
                export_btn.set_enabled(True)
                sign_btn.set_enabled(not case.record.signed)

        export_btn.on_click(export)


def _sign(case: Case) -> None:
    # Never sign over tampered evidence (audit P1.9).
    mismatches = case.verify_custody()
    if mismatches:
        ui.notify(
            f"Cannot sign: {len(mismatches)} evidence file(s) fail chain-of-custody. "
            "Re-acknowledge legitimately changed files on the Evidence step (then re-run), "
            "or fork the case (`bitig case fork`) if a file is missing or should not "
            "have changed.",
            type="negative",
            multi_line=True,
        )
        return
    # mark_signed renders + freezes the sealed report itself (audit P1.5/P1.7).
    try:
        payload = case.mark_signed()
    except (CaseError, ReportRendererError) as exc:
        ui.notify(str(exc), type="negative")
        return
    ui.notify(f"signed at {payload['signed_at']}", type="positive")
    ui.navigate.to(f"/case/{case.record.id}/report")


async def _export_pdf(case: Case, button: ui.button) -> None:
    """Export the report to PDF (spec §7 step 6).

    For a signed case this renders the frozen ``signed.html`` snapshot, so it
    cannot invalidate the sealed report hash (audit P1.7).
    """
    try:
        pdf_path = await io_bound(build_case_report, case, format="pdf")
    except ReportRendererError as exc:
        if button.is_deleted:  # the user has left the page
            return
        ui.notify(f"PDF export unavailable: {exc}", type="warning", multi_line=True)
        return
    if button.is_deleted:
        return
    ui.notify(f"PDF exported to {pdf_path}", type="positive")


def _verify_seal(case: Case) -> None:
    """Recompute and display the chain-of-custody seal status (audit P1.1).

    An optional key verifies an HMAC seal; without it an intact HMAC seal is
    reported as unverified rather than passed (audit 2026-09-26).
    """
    with ui.dialog() as dialog, ui.card().classes("bg-slate-900 text-slate-100 min-w-96"):
        ui.label("Seal verification").classes("text-lg font-semibold")
        key_input = ui.input(
            "Signature key (HMAC seals; leave empty for unsigned seals)", password=True
        ).classes("w-full")
        output = ui.column().classes("w-full gap-1")

        def run_check() -> None:
            output.clear()
            result = case.verify_seal(signature_key=key_input.value or None)
            with output:
                if not result.signed:
                    ui.label("Case is not signed — nothing to verify.").classes("bitig-muted")
                    return
                status = result.status
                if status == "verified":
                    headline, klass = "● PASS — seal intact and signed", "bitig-ok"
                elif status == "unsigned":
                    headline, klass = (
                        "● HASHES CONSISTENT — UNSIGNED seal (not tamper-evident)",
                        "bitig-err",
                    )
                elif status == "unverifiable":
                    headline, klass = (
                        "● CANNOT VERIFY — hashes consistent; enter the key to check the "
                        "HMAC signature",
                        "bitig-err",
                    )
                else:
                    headline, klass = "● FAIL — seal broken", "bitig-err"
                ui.label(headline).classes(f"bitig-mono {klass}")
                for c in result.checks:
                    mark = "✓" if c.ok else ("?" if c.unverifiable else "✗")
                    c_klass = "bitig-ok" if c.ok else "bitig-err"
                    ui.label(f"{mark} {c.name}: {c.detail}").classes(
                        f"bitig-mono text-xs {c_klass}"
                    )

        run_check()
        with ui.row().classes("w-full justify-end"):
            ui.button("Verify", on_click=run_check).props("flat color=amber")
            ui.button("Close", on_click=dialog.close).props("flat color=white")
    dialog.open()


# ---------------------------------------------------------------------------
# Body layouts
# ---------------------------------------------------------------------------


def _render_forensic_body(case: Case) -> None:
    result = load_latest_result(case)
    scalars = headline_scalars(case, result)

    # Title block
    ui.label(case.record.title).classes("text-2xl font-semibold")
    ui.label(
        f"Examiner: {case.record.examiner}  ·  Date: {_report_date(case)}  ·  case={case.record.id}"
    ).style("color: #555; font-family: var(--bitig-font-mono); font-size: 12px;")

    ui.html("<hr style='border-color: #ddd;'>")

    lr = lr_from_values(result.values) if result is not None else None
    values = result.values if result is not None else {}

    # Hp/Hd framing only accompanies an actual likelihood ratio (N-P1.8).
    if lr is not None:
        ui.label("Hypotheses").classes("text-lg font-semibold")
        ui.label("H_p (prosecution): the questioned text and the known texts share an author.")
        ui.label("H_d (defence):   the questioned text and the known texts do not share an author.")
    elif values.get("candidate"):
        ui.label("Question").classes("text-lg font-semibold")
        ui.label(
            "Whether the questioned document(s) were written by the candidate author "
            f"{values['candidate']!r}."
        )

    # Headline card: LR when a calibrated LR exists, else the GI verification
    # score — never the candidate's name (audit P1.10). The verbal rung is
    # classified from the RAW LR float, never the display string (audit P1.11).
    headline_label, headline_value = scalars[0] if scalars else ("score", "—")
    with ui.row().classes("w-full items-center gap-4 mt-2"):
        with (
            ui.column()
            .classes("p-4")
            .style(
                "border-left: 4px solid var(--bitig-accent); background: #fff; min-width: 200px;"
            )
        ):
            ui.label(headline_label).classes("bitig-mono").style("color: #555; font-size: 12px;")
            ui.label(headline_value).style(
                "font-family: var(--bitig-font-serif); font-size: 34px; color: #1a1a2e;"
            )
        if lr is not None:
            rung = lr_verbal_rung(lr)
            with ui.column().classes("gap-1"):
                ui.label("Verbal scale (ENFSI 2015), by order of magnitude:").style(
                    "font-size: 12px; color: #555;"
                )
                for label_, lo, hi in ladder_rows():
                    active = label_ == rung
                    style = (
                        "font-weight: 600; color: var(--bitig-accent);"
                        if active
                        else "color: #555;"
                    )
                    ui.label(f"  {label_}  ({lo}-{hi})").style(style)
        elif headline_label == "GI score":
            with ui.column().classes("gap-1"):
                for doc_id, score in gi_scores(values):
                    ui.label(f"{doc_id}: {fmt_scalar(score)}").classes("bitig-mono")
                ui.label(
                    "Uncalibrated General-Impostors verification score in [0, 1] — not a "
                    "likelihood ratio; no ENFSI rung applies until calibration is configured."
                ).style("font-size: 12px; color: #555; max-width: 320px;")

    if lr is not None:
        ui.label(f"Interpretation: {lr_verbal_statement(lr)}.").style(
            "font-size: 13px; color: #1a1a2e; font-weight: 600;"
        )

    # Method paragraph + chain of custody
    with ui.row().classes("w-full gap-6 mt-2"):
        with ui.column().classes("flex-1 gap-1"):
            ui.label("Method").classes("text-lg font-semibold")
            ui.label(forensic_method_paragraph(result, has_lr=lr is not None))
        with ui.column().classes("w-96 gap-1"):
            ui.label("Chain of custody").classes("text-lg font-semibold")
            for e in case.record.evidence.questioned + case.record.evidence.known:
                ui.label(
                    f"{e.role}: {e.path} — {e.tokens} tokens — sha256={short_hash(e.sha256)}"
                ).style("font-family: var(--bitig-font-mono); font-size: 12px;")
            if case.record.evidence.control:
                c = case.record.evidence.control
                ui.label(
                    f"control: {c.corpus_id} (n_docs={c.n_docs}; not used by the analysis)"
                ).style("font-family: var(--bitig-font-mono); font-size: 12px;")
    _render_custody_history(case)

    # Provenance footer
    ui.html("<hr style='border-color: #ddd;'>")
    if result and result.provenance:
        p = result.provenance
        ui.label(
            f"corpus={short_hash(p.corpus_hash)} · feature={short_hash(p.feature_hash or '')} · "
            f"study={short_hash(case.record.study_hash)} · seed={p.seed} · "
            f"bitig {p.bitig_version} · spaCy {p.spacy_model}"
        ).style("font-family: var(--bitig-font-mono); font-size: 11px; color: #777;")


def _render_research_body(case: Case) -> None:
    result = load_latest_result(case)
    scalars = headline_scalars(case, result)

    ui.label(case.record.title).classes("text-2xl font-semibold")
    ui.label(
        f"Examiner: {case.record.examiner}  ·  Date: {_report_date(case)}  ·  case={case.record.id}"
    ).style("color: #555; font-family: var(--bitig-font-mono); font-size: 12px;")
    ui.html("<hr style='border-color: #ddd;'>")

    ui.label("Research question").classes("text-lg font-semibold")
    ui.label(f"Recipe: {case.record.recipe}")

    # Headline result card
    with ui.row().classes("w-full gap-4 mt-2"):
        with (
            ui.column()
            .classes("p-4")
            .style(
                "border-left: 4px solid var(--bitig-accent); background: #fff; min-width: 200px;"
            )
        ):
            head_label, head_value = scalars[0] if scalars else ("result", "—")
            ui.label(head_label).classes("bitig-mono").style("color: #555; font-size: 12px;")
            ui.label(head_value).style(
                "font-family: var(--bitig-font-serif); font-size: 34px; color: #1a1a2e;"
            )
        with ui.column().classes("flex-1 gap-1"):
            ui.label("Method context").classes("text-lg font-semibold")
            method_text = result.method_name if result else "(no run yet)"
            ui.label(
                f"Result derived via {method_text} over the registered corpus. See the "
                "Findings step for figures and additional scalars."
            )

    ui.label("Methods").classes("text-lg font-semibold mt-2")
    ui.label(
        f"Recipe: {case.record.recipe}. Resolved configuration is committed alongside "
        f"the run artefacts under {case.runs_dir}/{case.record.latest_run or '<run_id>'}/."
    )

    _render_custody_history(case)


def _render_custody_history(case: Case) -> None:
    """Fork note and re-acknowledged evidence changes, as printed in the exported report."""
    fork_note = _fork_note(case)
    if fork_note:
        ui.label(fork_note)
    if case.record.custody_log:
        ui.label("Re-acknowledged evidence changes").classes("text-lg font-semibold mt-2")
        for e in case.record.custody_log:
            ui.label(
                f"{e['at']} — {e['by']} — {e['path']} — "
                f"{short_hash(e['old_sha256'])} → {short_hash(e['new_sha256'])} — {e['reason']}"
            ).style("font-family: var(--bitig-font-mono); font-size: 12px;")


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _report_date(case: Case) -> str:
    """Report date: the sign date for a signed case (so an old signed report
    doesn't restamp to today every time it's viewed — audit P3), else today."""
    if case.record.signed and case.record.signed_at:
        return case.record.signed_at[:10]  # 'YYYY-MM-DD' prefix of the ISO stamp
    return datetime.now(UTC).strftime("%Y-%m-%d")
