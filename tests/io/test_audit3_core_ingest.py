"""Metadata TSV edge cases and duplicate document ids in ``load_corpus``."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from bitig.io import load_corpus, load_metadata


def _folder(tmp_path: Path, tsv: str, *names: str) -> tuple[Path, Path]:
    for name in names:
        (tmp_path / name).write_text(f"text of {name}", encoding="utf-8")
    meta = tmp_path / "metadata.tsv"
    meta.write_text(tsv, encoding="utf-8")
    return tmp_path, meta


def test_row_with_a_blank_label_is_still_a_row(tmp_path: Path) -> None:
    folder, meta = _folder(tmp_path, "filename\tauthor\na.txt\t\nb.txt\tY\n", "a.txt", "b.txt")
    corpus = load_corpus(folder, metadata=meta)
    assert corpus.metadata_column("author") == [None, "Y"]


def test_table_without_rows_fails_strict_loading(tmp_path: Path) -> None:
    folder, meta = _folder(tmp_path, "filename\tauthor\n", "a.txt")
    with pytest.raises(ValueError, match=r"missing metadata for 1 file\(s\): \['a.txt'\]"):
        load_corpus(folder, metadata=meta)


def test_non_strict_loading_warns_about_missing_rows(tmp_path: Path, monkeypatch) -> None:
    folder, meta = _folder(tmp_path, "filename\tauthor\nb.txt\tY\n", "a.txt", "b.txt")
    seen: list[str] = []
    monkeypatch.setattr(
        logging.getLogger("bitig.io.ingest"), "warning", lambda msg, *a: seen.append(msg % a)
    )
    assert len(load_corpus(folder, metadata=meta, strict=False)) == 2
    assert seen == ["no metadata row for 1 file(s): ['a.txt']"]
    seen.clear()
    load_corpus(folder)  # no table given: nothing to warn about
    assert seen == []


def test_byte_order_mark_is_accepted(tmp_path: Path) -> None:
    meta = tmp_path / "metadata.tsv"
    meta.write_text("filename\tauthor\na.txt\tX\n", encoding="utf-8-sig")
    assert load_metadata(meta) == {"a.txt": {"author": "X"}}


def test_extra_cell_is_refused_with_its_line(tmp_path: Path) -> None:
    _, meta = _folder(tmp_path, "filename\tauthor\na.txt\tX\nb.txt\tY\tstray\n")
    with pytest.raises(ValueError, match=r"line 3: row for 'b.txt' has more cells"):
        load_metadata(meta)


def test_trailing_tabs_are_ignored(tmp_path: Path) -> None:
    folder, meta = _folder(tmp_path, "filename\tauthor\na.txt\tX\t\t \n", "a.txt")
    assert load_metadata(meta) == {"a.txt": {"author": "X"}}
    assert load_corpus(folder, metadata=meta).hash()


def test_files_sharing_a_stem_are_refused(tmp_path: Path) -> None:
    (tmp_path / "s").mkdir()
    for name in ("a.txt", "b.txt", "s/a.txt"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    with pytest.raises(ValueError, match="same document id") as exc:
        load_corpus(tmp_path, glob="**/*.txt")
    assert str(tmp_path / "a.txt") in str(exc.value)
    assert str(tmp_path / "s" / "a.txt") in str(exc.value)
    assert str(tmp_path / "b.txt") not in str(exc.value)
