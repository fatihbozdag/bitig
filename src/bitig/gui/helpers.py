"""Small helpers shared by the flat Ingest / Study / Run / Results / Forensic pages."""

from __future__ import annotations

import re
from typing import Any

LANGUAGE_CHOICES = {
    "en": "English",
    "tr": "Türkçe",
    "de": "Deutsch",
    "es": "Español",
    "fr": "Français",
}


def md_code(text: object) -> str:
    """``text`` as a markdown code span, so file names and ids keep their underscores."""
    flat = re.sub(r"\s*\n\s*", " ", str(text)).strip()
    return "`" + flat.replace("`", "'") + "`"


def md_exception(exc: BaseException) -> str:
    return md_code(f"{type(exc).__name__}: {exc}")


def required_number(widget: Any, label: str) -> float:
    """The widget's value; a cleared number field holds ``None``."""
    if widget.value is None:
        raise ValueError(f"{label} is required")
    return float(widget.value)
