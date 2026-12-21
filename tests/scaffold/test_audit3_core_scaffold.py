"""What `bitig init` writes must load, and must describe what `bitig run` does."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from bitig.cli import app
from bitig.config import load_config
from bitig.scaffold import scaffold_project


@pytest.mark.parametrize(
    "name",
    ["my-study", "2024", "null", "yes", "a: b", "#x", "[x]", 'say "hi": now', "x ", "özgün"],
)
def test_any_project_name_gives_a_loadable_study(tmp_path: Path, name: str) -> None:
    scaffold_project(name=name, target=tmp_path / "p")
    assert load_config(tmp_path / "p" / "study.yaml").name == name


def test_ordinary_names_stay_unquoted(tmp_path: Path) -> None:
    scaffold_project(name="my study", target=tmp_path / "p")
    assert "\nname: my study\n" in (tmp_path / "p" / "study.yaml").read_text(encoding="utf-8")


def test_cache_folder_is_gitignored(tmp_path: Path) -> None:
    scaffold_project(name="p", target=tmp_path / "p")
    lines = (tmp_path / "p" / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".bitig/" in lines


def test_instructions_mention_the_metadata_the_default_method_needs(tmp_path: Path) -> None:
    target = tmp_path / "p"
    result = CliRunner().invoke(app, ["init", "p", "--target", str(target)])
    assert result.exit_code == 0
    assert "metadata.tsv" in result.output
    readme = (target / "README.md").read_text(encoding="utf-8")
    study = (target / "study.yaml").read_text(encoding="utf-8")
    assert "lockfile" not in readme
    assert "bitig report" in readme and "bitig report" in study


def test_following_the_instructions_gives_a_working_run(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "p"
    scaffold_project(name="p", target=target)
    rows = ["filename\tauthor"]
    for author, word in (("X", "upon"), ("Y", "whilst")):
        for i in range(2):
            (target / "corpus" / f"{author}{i}.txt").write_text(f"the {word} of the law " * 5)
            rows.append(f"{author}{i}.txt\t{author}")
    (target / "corpus" / "metadata.tsv").write_text("\n".join(rows) + "\n")
    study = target / "study.yaml"
    text = study.read_text(encoding="utf-8")
    assert "  # metadata: corpus/metadata.tsv" in text
    study.write_text(text.replace("  # metadata:", "  metadata:"), encoding="utf-8")
    monkeypatch.chdir(target)
    result = CliRunner().invoke(app, ["run", "study.yaml"])
    assert result.exit_code == 0, result.output
