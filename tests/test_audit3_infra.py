"""Consistency checks over the packaging, release and CI configuration."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import bitig

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

# The sdist carries the tests but not the repository's CI configuration.
needs_repo = pytest.mark.skipif(not WORKFLOWS.is_dir(), reason="not a repository checkout")

# Import name -> distribution name, where they differ.
DISTRIBUTIONS = {
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
    "umap": "umap-learn",
    "webview": "pywebview",
}
# Declared for what they do behind another library rather than imported by name:
# pandas' parquet engine, plotly's static image export, spacy-stanza's backend, umap's and
# pymc's compiler.
INDIRECT = {"pyarrow", "kaleido", "stanza", "numba"}


def _requirements(names: list[str]) -> dict[str, Requirement]:
    parsed = [Requirement(name) for name in names]
    return {canonicalize_name(r.name): r for r in parsed if r.name != "bitig"}


BASE = _requirements(PROJECT["project"]["dependencies"])
EXTRAS = {k: _requirements(v) for k, v in PROJECT["project"]["optional-dependencies"].items()}
RUNTIME_EXTRAS = {k: v for k, v in EXTRAS.items() if k not in {"dev", "docs"}}


def _imported_distributions() -> set[str]:
    found: set[str] = set()
    for path in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found.update(alias.name.partition(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                found.add(node.module.partition(".")[0])
    found -= set(sys.stdlib_module_names) | {"bitig"}
    return {canonicalize_name(DISTRIBUTIONS.get(name, name)) for name in found}


def _workflow(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    return loaded


def _runs(job: dict[str, Any]) -> str:
    return "\n".join(step.get("run", "") for step in job["steps"])


def test_every_third_party_import_is_declared() -> None:
    declared = set(BASE).union(*RUNTIME_EXTRAS.values())
    assert _imported_distributions() - declared == set()


def test_every_runtime_dependency_is_used() -> None:
    declared = set(BASE).union(*RUNTIME_EXTRAS.values())
    assert declared - _imported_distributions() - INDIRECT == set()


@pytest.mark.parametrize(
    ("requirement", "broken", "working"),
    [
        # Fails at import with a current setuptools, or lacks nltk.
        (BASE["textstat"], "0.7.8", "0.7.9"),
        # `bitig --help` crashes with a current click.
        (BASE["typer"], "0.15.3", "0.15.4"),
        # SVC(probability=True) is gone in 1.11.
        (BASE["scikit-learn"], "1.11.0", "1.10.0"),
        # check_array() no longer takes force_all_finite on scikit-learn >= 1.8.
        (EXTRAS["cluster"]["umap-learn"], "0.5.7", "0.5.9.post2"),
        (EXTRAS["cluster"]["hdbscan"], "0.8.40", "0.8.41"),
        # Has no upper limit on numpy, so uv pairs it with a numpy it cannot run on.
        (EXTRAS["cluster"]["numba"], "0.53.1", "0.60.0"),
        (EXTRAS["bayesian"]["numba"], "0.53.1", "0.60.0"),
        # webview.FileDialog is new in 6.0.
        (EXTRAS["gui"]["pywebview"], "5.4", "6.0"),
        (EXTRAS["docs"]["mkdocs-material"], "10.0.0", "9.5.0"),
    ],
    ids=lambda value: value.name if isinstance(value, Requirement) else str(value),
)
def test_version_bounds_exclude_releases_known_to_fail(
    requirement: Requirement, broken: str, working: str
) -> None:
    assert not requirement.specifier.contains(broken)
    assert requirement.specifier.contains(working)


def test_mypy_targets_the_running_interpreter() -> None:
    """A pinned 3.11 target makes mypy stop at numpy's stubs on Python 3.12+."""
    assert "python_version" not in PROJECT["tool"]["mypy"]


def test_release_files_agree_on_the_version() -> None:
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert citation["version"] == bitig.__version__
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = re.search(r"^## (\S+)", changelog, flags=re.MULTILINE)
    assert heading is not None
    assert heading.group(1) == bitig.__version__


def test_sdist_ships_what_its_tests_read() -> None:
    include = PROJECT["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    assert "scripts/regenerate_function_words.py" in include
    assert {"tests", "examples/*/study.yaml", "CHANGELOG.md", "CITATION.cff"} <= set(include)
    assert "docs" not in include  # would add docs/superpowers, the internal planning notes
    for pattern in include:
        assert list(ROOT.glob(pattern)), pattern


@needs_repo
def test_hook_versions_match_the_dev_extra() -> None:
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    repos = {repo["repo"].rpartition("/")[2]: repo for repo in config["repos"]}
    for hook, package in (("ruff-pre-commit", "ruff"), ("mirrors-mypy", "mypy")):
        version = repos[hook]["rev"].removeprefix("v")
        assert str(EXTRAS["dev"][package].specifier) == f"=={version}"
    (mypy_hook,) = repos["mirrors-mypy"]["hooks"]
    assert {"numpy", "rich"} <= set(mypy_hook["additional_dependencies"])


@needs_repo
def test_actions_are_pinned_to_one_commit_each() -> None:
    pins: dict[str, set[str]] = {}
    for path in WORKFLOWS.glob("*.yml"):
        for job in _workflow(path.name)["jobs"].values():
            for step in job.get("steps", []):
                if "uses" in step:
                    action, _, ref = step["uses"].partition("@")
                    pins.setdefault(action, set()).add(ref)
    assert pins
    for action, refs in pins.items():
        assert len(refs) == 1, f"{action}: {refs}"
        assert re.fullmatch(r"[0-9a-f]{40}", next(iter(refs))), action


@needs_repo
def test_release_gate_tests_the_ref_it_publishes() -> None:
    publish = _workflow("publish.yml")["jobs"]
    (checkout,) = [
        s for s in publish["build"]["steps"] if s.get("uses", "").startswith("actions/checkout@")
    ]
    assert publish["tests"]["with"]["ref"] == checkout["with"]["ref"]
    ci = _workflow("ci.yml")
    # YAML 1.1 reads the bare key `on` as True.
    assert "ref" in ci[True]["workflow_call"]["inputs"]  # type: ignore[index]
    for name, job in ci["jobs"].items():
        (checkout,) = [s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@")]
        assert checkout.get("with", {}).get("ref") == "${{ inputs.ref }}", name


@needs_repo
def test_matrix_runs_macos_on_one_python_only() -> None:
    matrix = _workflow("ci.yml")["jobs"]["test"]["strategy"]["matrix"]
    assert matrix["os"] == ["ubuntu-latest"]
    assert matrix["python"] == ["3.11", "3.12", "3.13"]
    assert matrix["include"] == [{"os": "macos-latest", "python": "3.13"}]


@needs_repo
def test_multilang_jobs_cover_embeddings_and_european_models() -> None:
    jobs = _workflow("tests-multilang.yml")["jobs"]
    turkish = _runs(jobs["turkish"])
    assert "tests/features/test_embeddings.py" in turkish
    assert "tests/cli/test_embed_cmd.py" in turkish
    european = _runs(jobs["european"])
    # curated-transformers 0.1.x needs torch.jit.script, removed in torch 2.16.
    assert '"torch<2.16"' in european
    for language in ("de", "es", "fr"):
        assert f"ingest {language} {language}_dep_news_trf" in european


@needs_repo
def test_gitignore_covers_the_parse_cache() -> None:
    for path in (".bitig/cache/entry", "examples/quickstart/.bitig/cache/entry"):
        result = subprocess.run(
            ["git", "check-ignore", "-q", path], cwd=ROOT, check=False, capture_output=True
        )
        assert result.returncode == 0, path
