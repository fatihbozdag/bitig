"""Corpus ingestion from a directory of .txt files + optional metadata TSV."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from bitig.corpus import Corpus, Document
from bitig.languages import get_language
from bitig.plumbing.logging import get_logger

_log = get_logger(__name__)

_TEXT_GLOB = "*.txt"
_FILENAME_KEY = "filename"


def load_metadata(path: Path) -> dict[str, dict[str, Any]]:
    """Load a TSV metadata file into {filename: {field: value}}.

    The TSV must have a header row with a `filename` column; every other column becomes a metadata
    field on the document whose filename matches. A row with more cells than the header is an
    error; blank extra cells (trailing tabs) are ignored.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    # utf-8-sig also accepts the byte-order mark Excel and Notepad write.
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None or _FILENAME_KEY not in reader.fieldnames:
            raise ValueError(f"{path}: TSV must have a '{_FILENAME_KEY}' column")
        rows: dict[str, dict[str, Any]] = {}
        for row in reader:
            # DictReader collects cells beyond the header under the key None.
            extra = row.pop(None, None)  # type: ignore[call-overload]
            fname = row.pop(_FILENAME_KEY)
            if extra and any(cell.strip() for cell in extra):
                raise ValueError(
                    f"{path}, line {reader.line_num}: row for {fname!r} has more cells "
                    "than the header"
                )
            rows[fname] = {k: v for k, v in row.items() if v != ""}
    return rows


def load_corpus(
    path: Path,
    *,
    metadata: Path | None = None,
    strict: bool = True,
    glob: str = _TEXT_GLOB,
    encoding: str = "utf-8",
    language: str = "en",
) -> Corpus:
    """Load every text file under `path` into a Corpus, sorted by filename.

    If `metadata` is provided it must be a TSV readable by `load_metadata`. When `strict` is True
    (default), every file must have a matching metadata row; otherwise, files without metadata
    are included with an empty metadata dict and a warning. A row whose cells are blank still
    counts as a row.

    The filename without its extension is the document id, so two files that share it (possible
    with a recursive or wide `glob`) are refused.

    A leading byte-order mark is not part of the text.

    `language` must be a registered code (see bitig.LANGUAGES). Defaults to 'en'.
    """
    get_language(language)  # validates early; raises ValueError if unknown
    path = Path(path)
    if not path.is_dir():
        raise NotADirectoryError(path)

    meta_by_filename: dict[str, dict[str, Any]] = (
        load_metadata(metadata) if metadata is not None else {}
    )

    files = sorted(path.glob(glob))
    if not files:
        raise ValueError(f"{path}: no files matching {glob!r}")
    by_id: dict[str, list[str]] = {}
    for f in files:
        by_id.setdefault(f.stem, []).append(str(f))
    clashes = [paths for paths in by_id.values() if len(paths) > 1]
    if clashes:
        raise ValueError(f"files would get the same document id (their name): {clashes}")

    documents: list[Document] = []
    missing: list[str] = []
    for f in files:
        try:
            text = f.read_text(encoding=encoding).removeprefix("\ufeff")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{f} is not valid {encoding}: {exc}") from exc
        doc_meta = dict(meta_by_filename.get(f.name, {}))
        if metadata is not None and f.name not in meta_by_filename:
            missing.append(f.name)
        documents.append(Document(id=f.stem, text=text, metadata=doc_meta))

    if missing:
        if strict:
            raise ValueError(f"strict=True: missing metadata for {len(missing)} file(s): {missing}")
        _log.warning("no metadata row for %d file(s): %s", len(missing), missing)

    _log.info("loaded corpus: %d documents from %s", len(documents), path)
    return Corpus(documents=documents, language=language.lower())
