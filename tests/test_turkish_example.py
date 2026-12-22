"""examples/turkish_seyfettin: the stories hold decoded text and the fetch script writes such text."""

# ruff: noqa: RUF001  (Turkish dotless i, dashes)

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "turkish_seyfettin"
_STORIES = sorted((_EXAMPLE / "corpus").glob("*.txt"))


def test_stories_contain_no_html_entities() -> None:
    assert len(_STORIES) == 28
    texts = {p.name: p.read_text(encoding="utf-8") for p in _STORIES}
    assert [name for name, t in texts.items() if "&" in t or "acirc" in t] == []
    assert "Akkâ'yı saran" in texts["buyucu.txt"]
    assert ":— Hayır kızım, okuyor" in texts["bahar_ve_kelebekler.txt"]


def test_manifest_and_metadata_state_the_token_counts() -> None:
    stories = json.loads((_EXAMPLE / "manifest.json").read_text(encoding="utf-8"))["stories"]
    counts = {p.stem: len(p.read_text(encoding="utf-8").split()) for p in _STORIES}
    assert {s["slug"]: s["tokens"] for s in stories} == counts
    rows = (_EXAMPLE / "corpus" / "metadata.tsv").read_text(encoding="utf-8").splitlines()[1:]
    assert {r.split("\t")[0]: int(r.split("\t")[2]) for r in rows} == {
        f"{slug}.txt": n for slug, n in counts.items()
    }


@pytest.mark.parametrize(
    ("wikitext", "text"),
    [
        (":&mdash; H&acirc;l&acirc; ''tabi&icirc;''.", ":— Hâlâ tabiî."),
        (":&mdas; Hayır", ":— Hayır"),
        ("Akk'acirc;'yı saran", "Akkâ'yı saran"),
        ("<small>&ndash;1 &lt; 2&ndash;</small>", "–1 < 2–"),
    ],
)
def test_fetch_script_decodes_entities(wikitext: str, text: str) -> None:
    spec = importlib.util.spec_from_file_location("fetch_corpus", _EXAMPLE / "fetch_corpus.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module._strip_wiki(wikitext) == text
