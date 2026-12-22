"""Recipe registry for the Forensic Lab UI (spec §5.2, §3).

A *recipe* is a named investigative goal — "did this person write this?",
"which of N authors?", "how is this corpus structured?" — bundled with the
feature + method skeleton that answers it. Recipes are user-visible (the
brass-tile method picker in `method-picker.html`); the spec calls out five
named recipes plus a ``custom`` escape hatch that bypasses the gallery and
opens the raw YAML editor.

The Case data model (``bitig.cases``) stores a recipe id and a small
``overrides`` dict. ``resolve_recipe`` materialises both into a study.yaml-
shaped dict that ``bitig.config.StudyConfig`` validates. Mode is *derived*
from the resolved study, never set by the user — a study containing any
``verify`` method is forensic; everything else is research (spec §3).

The recipe definitions here are intentionally minimal: defaults that pass
``StudyConfig`` validation and exercise the right code path. Real-world
parameter tuning happens through the param drawer (spec §5.2), which writes
into ``overrides``.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from bitig.config.schema import StudyConfig

Mode = Literal["forensic", "research"]


@dataclass(frozen=True)
class ParamField:
    """One user-facing param surfaced in the recipe drawer (spec §5.2).

    ``target`` is a dotted path describing where the value lands in the
    resolved study dict — e.g. ``"features[mfw].n"`` means "find the
    feature with id 'mfw' and set its ``n`` param". The drawer widget
    layer (built later, step 4 of the build sequence) consumes this.
    """

    label: str
    kind: Literal["int", "float", "str", "select", "bool"]
    default: Any
    target: str
    options: tuple[str, ...] | None = None
    help: str | None = None
    minimum: int | None = None
    # For a setting that older cases do not hold: the value in force without it.
    # The drawer shows this and does not write it back unchanged.
    unset: Any = None


@dataclass(frozen=True)
class Recipe:
    """One investigative goal.

    The five non-custom recipes are user-visible. ``custom`` is the absence
    of a recipe: Case.load() may return a Case whose ``recipe == "custom"``
    and whose study.yaml was hand-edited via the Custom tile.
    """

    id: str
    title: str
    question: str
    mode: Mode
    default_features: tuple[dict[str, Any], ...]
    default_methods: tuple[dict[str, Any], ...]
    param_schema: tuple[ParamField, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Recipe definitions (spec §3 table)
# ---------------------------------------------------------------------------

# These entries are frozen: a stored case holds only a recipe id and overrides,
# so whatever it leaves out is read from here each time it is loaded. A changed
# value would change the study and break the seal of every existing case. What
# new cases do differently belongs in ``new_case_overrides``.

_MFW_FEATURE: dict[str, Any] = {
    "id": "mfw",
    "type": "mfw",
    "n": 500,
}

_IGNORE_CASE_HELP = "Count 'The' and 'the' as the same word (lowercase)."

_DELTA_OPTIONS = ("burrows", "cosine", "eder", "eder_simple", "argamon_linear", "quadratic")


# Cases from before the setting was stored keep the extractor's default: case counts.
_IGNORE_CASE_FIELD = ParamField(
    "Ignore case",
    "bool",
    True,
    "features[mfw].lowercase",
    help=_IGNORE_CASE_HELP,
    unset=False,
)


_IMPOSTERS_LR = Recipe(
    id="imposters_lr",
    title="Authorship verification",
    question="Did this person write this?",
    mode="forensic",
    default_features=(_MFW_FEATURE,),
    default_methods=(
        {
            "id": "verify",
            "kind": "verify",
            "features": "mfw",
            "group_by": "author",
            "candidate": "",
            "base_delta": "cosine",
            "n_iter": 100,
            "feature_frac": 0.5,
            "mfw_n": 500,
        },
    ),
    param_schema=(
        ParamField(
            "Candidate author",
            "str",
            "",
            "methods[verify].candidate",
            help="Author label of the known texts attributed to the suspect. Required.",
        ),
        ParamField(
            "MFW size",
            "int",
            500,
            "methods[verify].mfw_n",
            help="Number of most-frequent words to retain.",
            minimum=1,
        ),
        # General Impostors builds its own word list and has always folded case.
        ParamField(
            "Ignore case",
            "bool",
            True,
            "methods[verify].lowercase",
            help=_IGNORE_CASE_HELP,
            unset=True,
        ),
        ParamField(
            "Iterations",
            "int",
            100,
            "methods[verify].n_iter",
            help="Impostor projections.",
            minimum=1,
        ),
        ParamField(
            "Delta",
            "select",
            "cosine",
            "methods[verify].base_delta",
            options=_DELTA_OPTIONS,
        ),
        ParamField("Seed", "int", 42, "seed", minimum=0),
    ),
)


_DELTA_ATTRIBUTION = Recipe(
    id="delta_attribution",
    title="Delta attribution",
    question="Which author, out of N?",
    mode="research",
    default_features=(_MFW_FEATURE,),
    default_methods=(
        {
            "id": "delta",
            "kind": "delta",
            "features": "mfw",
            "group_by": "author",
            "variant": "burrows",
        },
    ),
    param_schema=(
        ParamField("MFW size", "int", 500, "features[mfw].n", minimum=1),
        _IGNORE_CASE_FIELD,
        ParamField(
            "Variant",
            "select",
            "burrows",
            "methods[delta].variant",
            options=_DELTA_OPTIONS,
        ),
        ParamField(
            "Group by",
            "str",
            "author",
            "methods[delta].group_by",
            help="Metadata column to attribute on.",
        ),
        ParamField("Seed", "int", 42, "seed", minimum=0),
    ),
)


_EXPLORATION = Recipe(
    id="exploration",
    title="Corpus exploration",
    question="How is this corpus structured?",
    mode="research",
    default_features=(_MFW_FEATURE,),
    default_methods=(
        {
            "id": "pca",
            "kind": "reduce",
            "features": "mfw",
            "group_by": "author",
            "variant": "pca",
            "n_components": 2,
        },
        {
            "id": "hierarchical",
            "kind": "cluster",
            "features": "mfw",
            "variant": "hierarchical",
        },
    ),
    param_schema=(
        ParamField("MFW size", "int", 500, "features[mfw].n", minimum=1),
        _IGNORE_CASE_FIELD,
        ParamField(
            "Reduction",
            "select",
            "pca",
            "methods[pca].variant",
            options=("pca", "umap"),
        ),
        ParamField("Group by", "str", "author", "methods[pca].group_by"),
        ParamField("Seed", "int", 42, "seed", minimum=0),
    ),
)


_ZETA_CONTRAST = Recipe(
    id="zeta_contrast",
    title="Group contrast (Zeta)",
    question="What distinguishes group A from group B?",
    mode="research",
    default_features=({"id": "tokens", "type": "word_ngram", "n": 1},),
    default_methods=(
        {
            "id": "zeta",
            "kind": "zeta",
            "features": "tokens",
            "group_by": "author",
            "variant": "classic",
        },
    ),
    param_schema=(
        ParamField(
            "Variant",
            "select",
            "classic",
            "methods[zeta].variant",
            options=("classic", "eder"),
        ),
        ParamField(
            "Group by",
            "str",
            "author",
            "methods[zeta].group_by",
            help="Metadata column splitting A vs B.",
        ),
        ParamField("Seed", "int", 42, "seed", minimum=0),
    ),
)


_BAYESIAN = Recipe(
    id="bayesian",
    title="Bayesian posterior",
    question="Bayesian author posterior over N candidates",
    mode="research",
    default_features=({"id": "function_words", "type": "function_word"},),
    default_methods=(
        {
            "id": "bayes",
            "kind": "bayesian",
            "features": "function_words",
            "group_by": "author",
        },
    ),
    param_schema=(
        ParamField("Group by", "str", "author", "methods[bayes].group_by"),
        ParamField("Seed", "int", 42, "seed", minimum=0),
    ),
)


RECIPES: dict[str, Recipe] = {
    r.id: r for r in (_IMPOSTERS_LR, _DELTA_ATTRIBUTION, _EXPLORATION, _ZETA_CONTRAST, _BAYESIAN)
}
"""Public registry. ``"custom"`` is intentionally absent — it signals the
*absence* of a recipe (study.yaml was hand-edited) rather than another row
here. Use ``is_custom(recipe_id)`` for the check."""


CUSTOM_RECIPE_ID = "custom"


def is_custom(recipe_id: str) -> bool:
    return recipe_id == CUSTOM_RECIPE_ID


# ---------------------------------------------------------------------------
# Resolution: recipe + overrides → study.yaml-shaped dict
# ---------------------------------------------------------------------------


def _get_recipe(recipe_id: str) -> Recipe:
    if recipe_id not in RECIPES:
        raise KeyError(
            f"Unknown recipe {recipe_id!r}. Known: {sorted(RECIPES)} or {CUSTOM_RECIPE_ID!r}."
        )
    return RECIPES[recipe_id]


# Feature types that count words and keep upper case apart unless told otherwise.
_WORD_COUNT_FEATURES = frozenset({"mfw", "word_ngram"})


def new_case_overrides(recipe_id: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """The overrides to store in a case that takes up ``recipe_id`` now.

    New cases count words case-insensitively, like the command-line methods.
    That is stored in the case as ``lowercase: true`` rather than changed in the
    recipe, because recipes are resolved each time a case is loaded: a case
    stored without the setting must keep the study it was run and signed with.

    Only lists that ``overrides`` leaves out are filled in; ``features`` or
    ``methods`` passed by the caller are stored as they are, and so is
    everything of a ``"custom"`` study.
    """
    out: dict[str, Any] = {}
    if not is_custom(recipe_id):
        recipe = _get_recipe(recipe_id)
        features = [
            {**f, "lowercase": True} if f["type"] in _WORD_COUNT_FEATURES else dict(f)
            for f in recipe.default_features
        ]
        # General Impostors ignores the feature and makes its own word list. It
        # folds case by default; written out so that the study says so.
        methods = [
            {**m, "lowercase": True} if m["kind"] == "verify" else dict(m)
            for m in recipe.default_methods
        ]
        if features != list(recipe.default_features):
            out["features"] = features
        if methods != list(recipe.default_methods):
            out["methods"] = methods
    out.update(overrides or {})
    return copy.deepcopy(out)


def resolve_recipe(
    recipe_id: str,
    overrides: dict[str, Any] | None = None,
    *,
    corpus_path: str = "",
    name: str | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Materialise ``recipe_id`` + ``overrides`` into a study.yaml dict.

    The returned dict is shaped for ``StudyConfig.model_validate``. It does
    NOT include a corpus path by default — Case.regenerate_study_yaml()
    fills that in from the Case's evidence directory.

    ``overrides`` is a shallow study.yaml-shaped dict; each of its top-level
    keys replaces the recipe's value wholesale (no deep merge). That includes
    the ``features`` and ``methods`` lists, because the YAML editor under the
    Custom tile already produces complete lists.

    What ``overrides`` leaves out gets the recipe's frozen values, under which
    ``mfw`` keeps upper and lower case apart. For the settings a new case
    starts with, pass ``new_case_overrides(recipe_id)``.

    Raises ``KeyError`` if ``recipe_id`` is unknown and not ``"custom"``.
    Calling with ``recipe_id == "custom"`` returns a copy of ``overrides``
    with ``corpus`` filled in if missing. For every recipe, ``name`` and
    ``seed`` replace an existing value when passed.
    """
    overrides = overrides or {}

    if is_custom(recipe_id):
        base: dict[str, Any] = dict(overrides)
    else:
        recipe = _get_recipe(recipe_id)
        base = {
            "features": [dict(f) for f in recipe.default_features],
            "methods": [dict(m) for m in recipe.default_methods],
        }
        for key, value in overrides.items():
            base[key] = value
    base = upgrade_legacy_keys(copy.deepcopy(base), fill_group_by=not is_custom(recipe_id))

    base.setdefault("corpus", {"path": corpus_path})
    if name is not None:
        base["name"] = name
    elif "name" not in base:
        base["name"] = recipe_id if not is_custom(recipe_id) else "custom-study"
    if seed is not None:
        base["seed"] = seed

    return base


# Parameter names written by bitig <= 0.3.1 recipes that no runner / extractor
# accepts (audit 2026-09-26 N-P0.1). Existing cases store them in
# ``record.overrides``; translate them on resolve so those cases run.
_LEGACY_METHOD_KEYS: dict[str, dict[str, str]] = {
    "verify": {"delta": "base_delta", "iterations": "n_iter", "subset_fraction": "feature_frac"},
    "reduce": {"algorithm": "variant"},
    "cluster": {"algorithm": "variant"},
}
_LEGACY_VALUES: dict[tuple[str, str], dict[str, str]] = {
    ("verify", "base_delta"): {"argamon": "argamon_linear"},
    ("delta", "variant"): {"argamon": "argamon_linear"},
    ("zeta", "variant"): {"craig": "classic"},
}
_LABELLED_KINDS = frozenset({"verify", "delta", "zeta", "bayesian"})


def _entry_fields(entry: dict[str, Any]) -> dict[str, Any]:
    """The dict holding an entry's extra fields (flat, or Pydantic-nested ``params``)."""
    params = entry.get("params")
    return params if isinstance(params, dict) else entry


def _rename(fields: dict[str, Any], old: str, new: str) -> None:
    if old in fields:
        value = fields.pop(old)
        fields.setdefault(new, value)


def upgrade_legacy_keys(study: dict[str, Any], *, fill_group_by: bool = True) -> dict[str, Any]:
    """Translate pre-0.3.2 recipe parameter names in place and return ``study``.

    ``fill_group_by`` gives the labelled methods (verify / delta / zeta /
    bayesian) ``group_by: author`` when missing — the old recipes left it
    unset, so they could never run. Custom studies pass ``False``: there the
    user owns every key.
    """
    mfw_sizes: dict[str, Any] = {}
    for feat in study.get("features") or []:
        if not isinstance(feat, dict):
            continue
        fields = _entry_fields(feat)
        if feat.get("type") == "mfw":
            _rename(fields, "top_n", "n")
            if "n" in fields:
                mfw_sizes[str(feat.get("id"))] = fields["n"]
        elif feat.get("type") in {"word_ngram", "char_ngram"}:
            # These extractors have no vocabulary cap; the old key was ignored-then-fatal.
            fields.pop("top_n", None)

    for method in study.get("methods") or []:
        if not isinstance(method, dict):
            continue
        kind = str(method.get("kind"))
        fields = _entry_fields(method)
        for old, new in _LEGACY_METHOD_KEYS.get(kind, {}).items():
            _rename(fields, old, new)
        for (value_kind, key), mapping in _LEGACY_VALUES.items():
            if kind == value_kind and fields.get(key) in mapping:
                fields[key] = mapping[fields[key]]
        if kind == "verify" and "mfw_n" not in fields:
            # Old imposters_lr set the MFW size on the feature, which GI ignores.
            feat_ref = method.get("features")
            if isinstance(feat_ref, str) and feat_ref in mfw_sizes:
                fields["mfw_n"] = mfw_sizes[feat_ref]
        if fill_group_by and kind in _LABELLED_KINDS and not method.get("group_by"):
            method["group_by"] = "author"
    return study


def derive_mode(study: StudyConfig | dict[str, Any]) -> Mode:
    """Forensic iff any method kind is ``verify``; research otherwise (spec §3).

    Accepts a ``StudyConfig`` or its dict form. The dict form is consulted
    leniently so callers can derive mode before the config is fully
    validated.
    """
    methods: list[Any]
    if isinstance(study, StudyConfig):
        methods = list(study.methods)
        for m in methods:
            if m.kind == "verify":
                return "forensic"
        return "research"

    methods = list(study.get("methods") or [])
    for m in methods:
        if isinstance(m, dict) and m.get("kind") == "verify":
            return "forensic"
    return "research"


_BRACKET_RE = re.compile(r"^(?P<list>features|methods)\[(?P<id>[^\]]+)\]$")


def _walk_target(study: dict[str, Any], target: str) -> tuple[dict[str, Any], str]:
    """Walk ``target`` into ``study`` and return ``(parent, leaf_key)``.

    Supports two shapes:
    * ``seed`` — a top-level scalar; returns ``(study, "seed")``.
    * ``features[id].field`` / ``methods[id].field`` — looks up the list
      entry with matching ``id``, then descends into ``params`` for any
      field outside the entry's declared slots (the same extras-collection
      behaviour that ``FeatureConfig`` / ``MethodConfig`` use).

    Raises :class:`KeyError` if the target can't be resolved (unknown
    list id, malformed path, etc.).
    """
    parts = target.split(".")
    if len(parts) == 1:
        return study, parts[0]
    if len(parts) != 2:
        raise KeyError(f"unsupported ParamField target shape: {target!r}")

    head, tail = parts
    m = _BRACKET_RE.match(head)
    if m is None:
        raise KeyError(f"unsupported ParamField target shape: {target!r}")
    bucket, item_id = m.group("list"), m.group("id")

    items: list[dict[str, Any]] = study.get(bucket) or []
    for entry in items:
        if isinstance(entry, dict) and entry.get("id") == item_id:
            # At the recipe layer the study is flat, so the field is a
            # top-level key of the entry. But if the entry is in the validated
            # *nested* form (Pydantic folds extras into ``params``) and the
            # field isn't a top-level key, target the ``params`` sub-dict —
            # otherwise a write would create entry[field] alongside the real
            # params[field], leaving the study inconsistent (audit P2).
            if tail not in entry and isinstance(entry.get("params"), dict):
                return entry["params"], tail
            return entry, tail
    raise KeyError(f"no {bucket[:-1]} with id={item_id!r} in study")


def read_param_target(study: dict[str, Any], target: str) -> Any:
    """Read the value at ``target`` from a resolved study dict (or None)."""
    try:
        parent, leaf = _walk_target(study, target)
    except KeyError:
        return None
    return parent.get(leaf)


def apply_param_target(study: dict[str, Any], target: str, value: Any) -> dict[str, Any]:
    """Return a new study dict with ``target`` set to ``value``.

    The input is not mutated. ``target`` follows the same syntax as
    :func:`read_param_target`. Raises :class:`KeyError` if the target is
    malformed or references an item id that isn't in ``study``.
    """
    out = copy.deepcopy(study)
    parent, leaf = _walk_target(out, target)
    parent[leaf] = value
    return out


def legacy_target_replacement(study: dict[str, Any], target: str) -> str | None:
    """The current form of a ``target`` that uses a pre-0.3.2 parameter name, else ``None``.

    :func:`upgrade_legacy_keys` drops such a key when the study already holds
    the current one, so a value written to it would be ignored.
    """
    head, _, leaf = target.partition(".")
    m = _BRACKET_RE.match(head)
    if m is None:
        return None
    for entry in study.get(m.group("list")) or []:
        if not isinstance(entry, dict) or entry.get("id") != m.group("id"):
            continue
        if m.group("list") == "features":
            renames = {"top_n": "n"} if entry.get("type") == "mfw" else {}
        else:
            renames = _LEGACY_METHOD_KEYS.get(str(entry.get("kind")), {})
        return f"{head}.{renames[leaf]}" if leaf in renames else None
    return None


def recipe_mode(recipe_id: str, study: StudyConfig | dict[str, Any] | None = None) -> Mode:
    """Mode for a recipe. For known recipes the declared mode wins. For
    ``"custom"`` the mode is derived from the resolved study (spec §3).
    """
    if is_custom(recipe_id):
        if study is None:
            raise ValueError("custom recipe requires a resolved study to derive mode")
        return derive_mode(study)
    if recipe_id not in RECIPES:
        raise KeyError(f"Unknown recipe {recipe_id!r}.")
    return RECIPES[recipe_id].mode


__all__ = [
    "CUSTOM_RECIPE_ID",
    "RECIPES",
    "Mode",
    "ParamField",
    "Recipe",
    "apply_param_target",
    "derive_mode",
    "is_custom",
    "new_case_overrides",
    "read_param_target",
    "recipe_mode",
    "resolve_recipe",
    "upgrade_legacy_keys",
]
