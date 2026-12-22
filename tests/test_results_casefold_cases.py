"""New cases count words case-insensitively; existing cases keep the study they have."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from bitig import recipes
from bitig.case_run import perform_run
from bitig.cases import Case, fork_case
from bitig.features import MFWExtractor
from bitig.recipes import RECIPES, resolve_recipe
from bitig.scaffold import scaffold_project

_MINI = Path(__file__).parent / "fixtures" / "mini_corpus"

_CUSTOM: dict[str, Any] = {
    "features": [{"id": "w", "type": "mfw", "n": 30}],
    "methods": [{"id": "d", "kind": "delta", "features": "w", "group_by": "author"}],
}
# As the 0.3.1 drawer stored them, with its parameter names.
_FROM_0_3_1: dict[str, Any] = {
    "features": [{"id": "mfw", "type": "mfw", "top_n": 300}],
    "methods": [
        {
            "id": "verify",
            "kind": "verify",
            "features": "mfw",
            "delta": "cosine",
            "iterations": 100,
            "subset_fraction": 0.5,
            "candidate": "Alice",
        }
    ],
}

# Cases stored without the setting, with the hashes of the study.yaml and of the
# case state that bitig 0.3.2 computed for them. A seal holds the second one.
_STORED: list[tuple[str, str, dict[str, Any], str, str]] = [
    (
        "bayesian",
        "bayesian",
        {},
        "23057651fe599b0b353ef6fc9383c92ad3f059dd71b1bebd444511f7cc5cb5d8",
        "d4793ebd61ae3763198a664bac51a65f8a969128d2f6f55a98df85b672233f27",
    ),
    (
        "delta_attribution",
        "delta_attribution",
        {},
        "ec729e45fdd290bd53322238c297191fc472b58a9958b463e871db42044220d2",
        "a1e365450454931244ef2e50d0b1d87a1692d379d5379d38d4fc966802def30c",
    ),
    (
        "exploration",
        "exploration",
        {},
        "3a38ec11b87354881d46208fdaec9a6e0034179d7ba2c619fe2d2ed3f291b7bb",
        "3df7205f18b9c6ebbdf9303f8a13acf5d8e1bc260bb1ca959fbfd5dfe02c637b",
    ),
    (
        "imposters_lr",
        "imposters_lr",
        {},
        "287cab21dab01fc6cbd6d270f1e41c08e8d523676b06df255468fc428dee3751",
        "88fadb4509bff8d5f58bf5a1451c8fd904086dea34c91f048c16b78d6fa4aa22",
    ),
    (
        "zeta_contrast",
        "zeta_contrast",
        {},
        "493c379faafde6845c3cace1e79c0dffbff3677d9798bc886acda4ecb3e9906c",
        "9c063f38731098dc46040728cf289f0db8a8a8706a6d45a4fdd508f0f3ee7422",
    ),
    (
        "edited",
        "delta_attribution",
        {
            "features": [{"id": "mfw", "type": "mfw", "n": 40}],
            "methods": [
                {
                    "id": "delta",
                    "kind": "delta",
                    "features": "mfw",
                    "group_by": "author",
                    "variant": "burrows",
                }
            ],
        },
        "29931fd078c5adfe57bff9a5ef4a50035ff80e9ef1758b8795cec7b571c0bcae",
        "cefdd62c21d65753d803130a4bd80b0b7432bcd27895ec343fc29b82d1c44516",
    ),
    (
        "custom",
        "custom",
        _CUSTOM,
        "db959ed0121c9516ccc998700033915a46ecda70b8e1ad0a57467d719fd7521c",
        "ce30c065e0f7ebc53d50e6a2fbd6697cec6bf65de18efd450935d3798860eb3b",
    ),
    (
        "from-0.3.1",
        "imposters_lr",
        _FROM_0_3_1,
        "895ad74c686369c3aeaa4709b0b09538a22062036eec18c97b74495d2d48a89d",
        "7f3574e3e3c8ef9af6721a13c788b4dac55dc182803f0f022db2520ce96b30a9",
    ),
]


def _stored_case(root: Path, recipe: str, overrides: dict[str, Any], case_id: str = "old") -> Case:
    """A case directory as written before the setting was stored."""
    case_dir = root / case_id
    evidence: dict[str, list[dict[str, Any]]] = {"questioned": [], "known": []}
    for role, name, author in (
        ("questioned", "alice_two.txt", None),
        ("known", "alice_one.txt", "Alice"),
        ("known", "bob_one.txt", "Bob"),
        ("known", "bob_two.txt", "Bob"),
    ):
        path = case_dir / "evidence" / role / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(_MINI / name, path)
        entry: dict[str, Any] = {
            "path": f"evidence/{role}/{name}",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "tokens": 20,
            "role": role,
        }
        evidence[role].append(entry | ({"author": author} if author else {}))
    (case_dir / "runs").mkdir()
    (case_dir / "report").mkdir()
    record = {
        "id": case_id,
        "title": "t",
        "created_at": "2026-01-01T00:00:00Z",
        "examiner": "x",
        "recipe": recipe,
        "mode": "forensic" if recipe == "imposters_lr" else "research",
        "evidence": evidence,
        "overrides": overrides,
    }
    (case_dir / "case.json").write_text(json.dumps(record), encoding="utf-8")
    case = Case.load(case_dir)
    case.regenerate_study_yaml()
    case.save()
    return Case.load(case_dir)


def _new_case(root: Path, recipe: str, **kwargs: Any) -> Case:
    return Case.create(root, id="new", title="t", examiner="x", recipe=recipe, **kwargs)


def _word_features(case: Case) -> list[Any]:
    """``lowercase`` of every word-counting feature in the resolved study."""
    return [
        f.get("lowercase")
        for f in case.resolved_study_dict()["features"]
        if f["type"] in {"mfw", "word_ngram"}
    ]


# --- new cases --------------------------------------------------------------


@pytest.mark.parametrize("recipe", sorted(RECIPES))
def test_new_cases_store_the_setting(tmp_path: Path, recipe: str) -> None:
    case = Case.load(_new_case(tmp_path, recipe).root)
    assert all(v is True for v in _word_features(case))
    assert bool(_word_features(case)) == (recipe != "bayesian")  # function words always fold
    for method in case.resolved_study_dict()["methods"]:
        assert method.get("lowercase") is (True if method["kind"] == "verify" else None)
    # In case.json itself, so that the recipe is free to change later.
    stored = json.loads(case.case_json_path.read_text("utf-8"))["overrides"]
    assert ("lowercase" in json.dumps(stored)) == (recipe != "bayesian")
    # Nothing else differs from what the recipe resolved to before.
    study = case.resolved_study_dict(fill_targets=False)
    for entry in [*study["features"], *study["methods"]]:
        entry.pop("lowercase", None)
    assert study == resolve_recipe(recipe, corpus_path="evidence", name="new")


def test_settings_given_at_creation_are_kept(tmp_path: Path) -> None:
    partly = _new_case(tmp_path / "a", "delta_attribution", overrides={"seed": 7})
    assert partly.resolved_study_dict()["seed"] == 7
    assert _word_features(partly) == [True]

    features = [{"id": "mfw", "type": "mfw", "n": 9, "lowercase": False}]
    given = _new_case(tmp_path / "b", "delta_attribution", overrides={"features": features})
    assert given.record.overrides == {"features": features}
    custom = _new_case(tmp_path / "c", "custom", overrides=_CUSTOM)
    assert custom.record.overrides == _CUSTOM


def test_the_extractor_default_is_unchanged() -> None:
    assert MFWExtractor().lowercase is False


# --- existing cases ---------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "recipe", "overrides", "study_sha", "state_sha"), _STORED, ids=[s[0] for s in _STORED]
)
def test_stored_cases_resolve_to_the_same_study(
    tmp_path: Path,
    name: str,
    recipe: str,
    overrides: dict[str, Any],
    study_sha: str,
    state_sha: str,
) -> None:
    case = _stored_case(tmp_path, recipe, overrides)
    assert hashlib.sha256(case.study_yaml_path.read_bytes()).hexdigest() == study_sha
    assert case._case_state_hash() == state_sha
    assert "lowercase" not in case.study_yaml_path.read_text("utf-8")
    assert case.record.overrides == overrides

    # A fork stays comparable with its parent; editing another setting too.
    fork = fork_case(case.root, "old-b")
    assert fork.record.overrides == overrides
    assert "lowercase" not in fork.study_yaml_path.read_text("utf-8")
    case.set_param("seed", 7)
    assert "lowercase" not in case.study_yaml_path.read_text("utf-8")


@pytest.mark.parametrize("target", ["exploration", "delta_attribution"])
def test_an_explicit_recipe_change_takes_the_new_setting(tmp_path: Path, target: str) -> None:
    case = _stored_case(tmp_path, "delta_attribution", {})
    case.change_recipe(target)
    assert _word_features(Case.load(case.root)) == [True]


def test_a_custom_study_is_stored_as_written(tmp_path: Path) -> None:
    case = _stored_case(tmp_path, "delta_attribution", {})
    case.change_recipe("custom", _CUSTOM)
    assert case.record.overrides == _CUSTOM


def test_runs_of_old_and_new_cases(tmp_path: Path) -> None:
    """Author A writes in capitals, B does not; folded, the letter reads like A."""
    texts = {
        "a1": ("known", "A", "ALPHA BETA ALPHA BETA delta " * 9),
        "a2": ("known", "A", "ALPHA BETA BETA ALPHA delta " * 9),
        "b1": ("known", "B", "alpha gamma gamma gamma delta " * 9),
        "b2": ("known", "B", "beta gamma gamma gamma delta " * 9),
        "q": ("questioned", None, "alpha beta alpha beta delta " * 9),
    }

    def attributed(case: Case) -> str:
        for name, (role, author, text) in texts.items():
            src = tmp_path / f"{name}.txt"
            src.write_text(text, encoding="utf-8")
            case.add_evidence(src, role=role, author=author)  # type: ignore[arg-type]
        outcome = perform_run(case)
        assert outcome.status == "succeeded", outcome.message
        path = case.runs_dir / str(outcome.run_id) / "delta" / "result.json"
        return str(json.loads(path.read_text("utf-8"))["values"]["attributions"]["q"])

    old = _stored_case(tmp_path / "cases", "delta_attribution", {})
    for entry in old.record.evidence.all_files():
        (old.root / entry.path).unlink()
    old.record.evidence.questioned.clear()
    old.record.evidence.known.clear()
    old.save()
    assert attributed(old) == "B"
    assert attributed(_new_case(tmp_path / "cases", "delta_attribution")) == "A"


# --- resolve_recipe and new projects ----------------------------------------


def test_stored_settings_are_resolved_with_the_frozen_values() -> None:
    for recipe in RECIPES:
        assert "lowercase" not in json.dumps(resolve_recipe(recipe))
    with pytest.raises(KeyError, match="Unknown recipe"):
        recipes.new_case_overrides("nope")


def test_scaffolded_study_sets_lowercase(tmp_path: Path) -> None:
    from bitig.config import load_config

    config = load_config(scaffold_project("p", tmp_path / "p") / "study.yaml")
    (feature,) = config.features
    assert feature.params == {"n": 1000, "min_df": 2, "scale": "zscore", "lowercase": True}
