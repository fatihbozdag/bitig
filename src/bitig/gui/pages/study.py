"""Study page — choose a feature + method and write a minimal study.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml
from nicegui import ui

from bitig.gui.filepicker import is_native_available, pick_save_path
from bitig.gui.helpers import required_number
from bitig.gui.layout import page_shell
from bitig.gui.state import get_state

_METHODS = {
    "delta": "Burrows Delta — nearest-author-centroid (small, known-author corpora)",
    "zeta": "Zeta — Craig distinctive-words contrast",
    "reduce": "PCA reduce — low-dim projection of a feature matrix",
    "cluster": "Hierarchical cluster — unsupervised grouping",
    "consensus": "Bootstrap consensus — stability across many MFW bands",
    "classify": "Classify (logreg) — cross-validated supervised",
    "bayesian": "Bayesian — Wallace-Mosteller-style authorship attribution",
}
_FEATURES = {
    "mfw": "Most-frequent words",
    "char_ngram": "Character n-grams",
    "word_ngram": "Word n-grams",
    "function_word": "Function words",
    "punctuation": "Punctuation rates",
    "lexical_diversity": "Lexical diversity (TTR, MATTR, MTLD)",
    "readability": "Readability indices (Flesch, Gunning-Fog, …)",
}
_METHODS_NEEDING_GROUP_BY = ("delta", "zeta", "classify", "bayesian")
# These work on the corpus directly and never read a feature matrix.
_METHODS_NOT_USING_FEATURE = ("consensus", "zeta")
# Features that count words; the only ones here with a case setting.
_WORD_COUNT_FEATURES = ("mfw", "word_ngram")

# Method-kind → {variant_id: label}. Consensus / classify / bayesian have no
# user-facing variants in the runner today, so they map to {} and the variant
# select is hidden.
_VARIANTS: dict[str, dict[str, str]] = {
    "delta": {
        "burrows": "Burrows (classic)",
        "cosine": "Cosine",
        "argamon_linear": "Argamon Linear (L2)",
        "quadratic": "Quadratic (L2²)",
        "eder": "Eder (rank-weighted)",
        "eder_simple": "Eder Simple (L1)",
    },
    "reduce": {
        "pca": "PCA",
        "mds": "MDS",
        "tsne": "t-SNE",
        "umap": "UMAP",
    },
    "cluster": {
        "hierarchical": "Hierarchical (Ward)",
        "kmeans": "KMeans",
        "hdbscan": "HDBSCAN",
    },
    "zeta": {
        "classic": "Classic (Craig)",
        "eder": "Eder",
    },
    "consensus": {},
    "classify": {},
    "bayesian": {},
}


@ui.page("/study")
def study_page() -> None:
    state = get_state()

    with page_shell("Study"):
        if state.corpus_path is None:
            ui.markdown("_No corpus loaded yet._ Go to **Ingest** and load a corpus first.")
            ui.button("← Ingest", on_click=lambda: ui.navigate.to("/ingest")).props("flat")
            return

        # The state is shared by every open tab. Save must write the corpus shown
        # here, not one that another tab has loaded since.
        corpus_path, metadata_path, language = (
            state.corpus_path,
            state.metadata_path,
            state.language,
        )
        ui.markdown(
            f"**Corpus:** `{corpus_path}` ({state.corpus_doc_count} documents, "
            f"language: {language})"
        )

        ui.markdown("### 2. Configure a study")
        method_select = ui.select(options=_METHODS, value="delta", label="Method").classes("w-full")

        variant_options = _VARIANTS["delta"]
        variant_select = ui.select(
            options=variant_options,
            value=next(iter(variant_options)),
            label="Variant",
        ).classes("w-full")

        def _refresh_variant_options() -> None:
            opts = _VARIANTS.get(method_select.value, {})
            variant_select.options = opts
            variant_select.value = next(iter(opts), None)
            variant_select.set_visibility(bool(opts))
            variant_select.update()

        feature_select = ui.select(options=_FEATURES, value="mfw", label="Feature").classes(
            "w-full"
        )

        with ui.row().classes("gap-4 flex-wrap"):
            top_n_input = ui.number(label="MFW n (top words)", value=200, min=10, max=5000).classes(
                "w-40"
            )
            ngram_n_input = ui.number(label="n (n-gram length)", value=3, min=1, max=6).classes(
                "w-32"
            )
            ignore_case_switch = ui.switch("Ignore case (lowercase)", value=True).tooltip(
                "Count 'The' and 'the' as the same word, as the command-line methods do."
            )
            n_clusters_input = ui.number(
                label="n_clusters (cluster)", value=2, min=2, max=20
            ).classes("w-40")
            n_components_input = ui.number(
                label="n_components (reduce)", value=2, min=2, max=10
            ).classes("w-40")
            perplexity_input = (
                ui.number(label="perplexity (t-SNE)", value=30, min=1)
                .props('hint="must be below the number of documents"')
                .classes("w-56")
            )
            top_k_input = ui.number(label="top_k (zeta)", value=20, min=5, max=200).classes("w-32")

        def _refresh_visibility() -> None:
            uses_feature = method_select.value not in _METHODS_NOT_USING_FEATURE
            feature_select.set_visibility(uses_feature)
            ignore_case_switch.set_visibility(
                uses_feature and feature_select.value in _WORD_COUNT_FEATURES
            )
            perplexity_input.set_visibility(
                method_select.value == "reduce" and variant_select.value == "tsne"
            )

        def _on_method_change() -> None:
            _refresh_variant_options()
            _refresh_visibility()

        method_select.on_value_change(lambda _e: _on_method_change())
        variant_select.on_value_change(lambda _e: _refresh_visibility())
        feature_select.on_value_change(lambda _e: _refresh_visibility())
        _refresh_visibility()

        group_by_input = ui.input(
            label="Group-by metadata column (for delta / zeta / classify / bayesian)",
            value="author" if "author" in state.corpus_metadata_cols else "",
        ).classes("w-64")

        default_path = corpus_path.parent / "study.yaml"
        with ui.row().classes("w-full items-end gap-2"):
            out_path_input = ui.input(
                label="Save study.yaml to",
                value=str(state.study_path or default_path),
            ).classes("flex-1")

            async def browse_save() -> None:
                chosen = await pick_save_path(
                    default_filename="study.yaml",
                    file_types=("YAML files (*.yaml;*.yml)", "All files (*.*)"),
                )
                if chosen:
                    out_path_input.value = chosen

            save_as_btn = ui.button("Save as…", icon="save", on_click=browse_save).props("outline")
            native_study = is_native_available()
            save_as_btn.set_enabled(native_study)
            if not native_study:
                save_as_btn.tooltip(
                    "Save-as dialog works only in native mode; type the path instead."
                )

        status = ui.markdown("")

        def save() -> None:
            try:
                study = build_study()
            except ValueError as exc:
                status.set_content(f"**error:** {exc}")
                return

            out_path = Path(out_path_input.value.strip()).expanduser()
            try:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(yaml.safe_dump(study, sort_keys=False))
            except OSError as exc:
                status.set_content(f"**error:** {exc}")
                return
            state.study_path = out_path
            status.set_content(f"**saved:** `{out_path}`")

        def build_study() -> dict[str, object]:
            method_kind = method_select.value
            uses_feature = method_kind not in _METHODS_NOT_USING_FEATURE
            feat_id = feature_select.value
            feat_type = feat_id
            feat_params: dict[str, object] = {}
            # MFW's "n" is top-n-words; n-grams' "n" is the gram length.
            # Other extractors (function_word, punctuation, lexical_diversity,
            # readability) run fine with their defaults.
            if uses_feature and feat_type == "mfw":
                feat_params["n"] = int(required_number(top_n_input, "MFW n"))
            elif uses_feature and feat_type in ("char_ngram", "word_ngram"):
                feat_params["n"] = int(required_number(ngram_n_input, "n-gram length"))
            if uses_feature and feat_type in _WORD_COUNT_FEATURES:
                # Written out: the extractors keep case apart unless told otherwise.
                feat_params["lowercase"] = bool(ignore_case_switch.value)

            if method_kind == "bayesian" and feat_type in ("mfw", "char_ngram", "word_ngram"):
                # The Bayesian attributor models counts; MFW defaults to z-scores,
                # which it rejects (audit 2026-09-26 P2).
                feat_params["scale"] = "none"
            method_params: dict[str, object] = {}
            if _VARIANTS.get(method_kind) and variant_select.value:
                method_params["variant"] = variant_select.value
            method_cfg: dict[str, object] = {
                "id": f"{method_kind}_1",
                "kind": method_kind,
                "params": method_params,
            }
            if uses_feature:
                method_cfg["features"] = feat_id
            if method_kind in _METHODS_NEEDING_GROUP_BY:
                if not group_by_input.value.strip():
                    raise ValueError(
                        "`group_by` is required for delta / zeta / classify / bayesian."
                    )
                method_cfg["group_by"] = group_by_input.value.strip()
            if method_kind == "classify":
                method_params["estimator"] = "logreg"
            if method_kind == "cluster":
                # Only the params each clusterer accepts: the runner now rejects
                # unknown ones (k-means has no linkage; HDBSCAN no n_clusters).
                cluster_variant = method_params.get("variant", "hierarchical")
                if cluster_variant in {"hierarchical", "kmeans"}:
                    method_params["n_clusters"] = int(
                        required_number(n_clusters_input, "n_clusters")
                    )
                if cluster_variant == "hierarchical":
                    method_params["linkage"] = "ward"
            if method_kind == "reduce":
                method_params["n_components"] = int(
                    required_number(n_components_input, "n_components")
                )
                if method_params.get("variant") == "tsne":
                    method_params["perplexity"] = required_number(perplexity_input, "perplexity")
            if method_kind == "zeta":
                method_params["top_k"] = int(required_number(top_k_input, "top_k"))

            return {
                "seed": 42,
                "preprocess": {"language": language, "spacy": {}},
                "corpus": {
                    "path": str(corpus_path),
                    **({"metadata": str(metadata_path)} if metadata_path else {}),
                },
                "features": (
                    [{"id": feat_id, "type": feat_type, "params": feat_params}]
                    if uses_feature
                    else []
                ),
                "methods": [method_cfg],
                "output": {"dir": "runs", "timestamp": True},
            }

        with ui.row().classes("gap-2 mt-2"):
            ui.button("Save study.yaml", on_click=save).props("color=primary")
            ui.button(
                "Next: Run →",
                on_click=lambda: ui.navigate.to("/run"),
            ).props("flat")
