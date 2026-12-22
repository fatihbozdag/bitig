"""The bootstrap consensus is a valid tree of mutually compatible, well-attested clades."""

from __future__ import annotations

import itertools
import re
from collections import Counter
from pathlib import Path

import pytest

from bitig.corpus import Corpus, Document
from bitig.methods.consensus import (
    BootstrapConsensus,
    _build_newick,
    nest_clades,
    select_compatible_clades,
)

_FED = Path(__file__).parent.parent / "fixtures" / "federalist"


def _federalist() -> list[Document]:
    return [
        Document(id=p.stem, text=p.read_text(encoding="utf-8")) for p in sorted(_FED.glob("*.txt"))
    ]


def _parse(newick: str) -> tuple[list[str], dict[frozenset[str], float]]:
    """Leaves in order, and the support of every labelled clade (unquoted names only)."""
    leaves: list[str] = []
    clades: dict[frozenset[str], float] = {}
    stack: list[int] = []
    tokens = re.findall(r"[(),;]|[^(),;]+", newick)
    for previous, token in itertools.pairwise(["", *tokens]):
        if token == "(":
            stack.append(len(leaves))
        elif token == ")":
            start = stack.pop()
        elif token not in ",;":
            if previous == ")":
                clades[frozenset(leaves[start:])] = float(token)
            else:
                leaves.append(token)
    assert not stack and tokens[-1] == ";"
    return leaves, clades


@pytest.fixture(scope="module", params=[42, 1])
def values(request: pytest.FixtureRequest) -> dict:
    corpus = Corpus(documents=_federalist())
    fitted = BootstrapConsensus(mfw_bands=[100, 200], replicates=25, seed=request.param)
    return fitted.fit_transform(corpus).values


def test_every_document_is_a_leaf_exactly_once(values: dict) -> None:
    leaves, _ = _parse(values["newick"])
    assert Counter(leaves) == Counter(values["document_ids"])


def test_consensus_clades_are_the_tree(values: dict) -> None:
    clades = values["consensus_clades"]
    assert clades
    _, drawn = _parse(values["newick"])
    assert drawn == {frozenset(c["members"]): round(c["support"], 2) for c in clades}
    for c in clades:
        assert c["support"] == values["support"][",".join(c["members"])] > 0.5
        assert c["eligible_trees"] >= 5  # a tenth of the 50 trees
    for a, b in itertools.combinations([set(c["members"]) for c in clades], 2):
        assert a <= b or b <= a or not a & b


def test_consensus_keeps_every_clade_that_fits(values: dict) -> None:
    """Greedy: a rejected majority clade contradicts an accepted one with at least its support."""
    accepted = {frozenset(c["members"]): c["support"] for c in values["consensus_clades"]}
    assert list(accepted.values()) == sorted(accepted.values(), reverse=True)
    # Pairs occur together in about 60% of the trees, so the floor cannot be what excludes them.
    for key, s in values["support"].items():
        pair = frozenset(key.split(","))
        if len(pair) == 2 and s > 0.5 and pair not in accepted:
            assert any(pair & c and not pair <= c and t >= s for c, t in accepted.items())


def test_clade_seen_in_a_single_tree_is_not_accepted() -> None:
    """With 13 documents and two trees, a clade can fit into one tree only and has support 1.0."""
    corpus = Corpus(documents=_federalist())
    values = BootstrapConsensus(mfw_bands=[100], replicates=2, seed=3).fit_transform(corpus).values
    assert all(c["eligible_trees"] == 2 for c in values["consensus_clades"])
    accepted = [set(c["members"]) for c in values["consensus_clades"]]
    fits = [
        key
        for key, s in values["support"].items()
        if s == 1.0
        and set(key.split(",")) not in accepted
        and all(
            set(key.split(",")) <= c or c <= set(key.split(",")) or not c & set(key.split(","))
            for c in accepted
        )
    ]
    assert fits  # they would have joined the tree without the floor


def test_unchanged_when_every_tree_holds_every_document() -> None:
    """One shared denominator: majority clades were already compatible, so nothing moves."""
    docs = _federalist()
    fitted = BootstrapConsensus(mfw_bands=[100, 200, 300], replicates=2, subsample=1.0)
    values = fitted.fit_transform(Corpus(documents=docs)).values
    majority = {frozenset(k.split(",")) for k, s in values["support"].items() if s > 0.5}
    assert {frozenset(c["members"]) for c in values["consensus_clades"]} == majority
    assert (
        values["newick"]
        == "((((fed_10,fed_51)0.67,fed_49)0.67,(fed_11,fed_12)1.00,(fed_14,fed_37)1.00,fed_01,fed_02,fed_13)0.67,((fed_04,fed_05)0.67,fed_03)0.67);"
    )
    # ... and the order of the documents plays no part.
    again = fitted.fit_transform(Corpus(documents=docs[::-1])).values
    assert again["newick"] == values["newick"]
    assert again["consensus_clades"] == values["consensus_clades"]


def test_low_threshold_still_gives_a_tree() -> None:
    fitted = BootstrapConsensus(mfw_bands=[50, 300], replicates=5, support_threshold=0.0)
    values = fitted.fit_transform(Corpus(documents=_federalist())).values
    assert sorted(_parse(values["newick"])[0]) == values["document_ids"]


def test_selection_and_newick_do_not_depend_on_input_order() -> None:
    support = {
        frozenset("ab"): 0.9,
        frozenset("bc"): 0.9,  # tie with ab, fewer trees
        frozenset("abcd"): 0.6,
        frozenset("de"): 0.7,  # contradicts abcd with more support
        frozenset("fgh"): 0.55,
        frozenset("gh"): 0.55,
    }
    eligible = dict.fromkeys(support, 10) | {frozenset("ab"): 11}
    expected = "(((g,h)0.55,f)0.55,(a,b)0.90,(d,e)0.70,c);"
    for items in itertools.permutations(support.items()):
        accepted = select_compatible_clades(dict(items), eligible)
        assert _build_newick(list("hgfedcba"), accepted) == expected


def test_equal_evidence_is_decided_by_size_then_name() -> None:
    support = {frozenset("bc"): 0.8, frozenset("ab"): 0.8}
    assert list(select_compatible_clades(support)) == [frozenset("ab")]
    support[frozenset("bcd")] = 0.8
    assert list(select_compatible_clades(support)) == [frozenset("bcd"), frozenset("bc")]


def test_nest_clades_attaches_each_clade_to_its_smallest_container() -> None:
    clades = [frozenset(c) for c in ("ab", "abc", "abcde", "fg")]
    assert nest_clades(clades) == {
        None: [frozenset("abcde"), frozenset("fg")],
        frozenset("abcde"): [frozenset("abc")],
        frozenset("abc"): [frozenset("ab")],
        frozenset("ab"): [],
        frozenset("fg"): [],
    }


def test_small_subsample_that_resolves_nothing_warns() -> None:
    docs = [
        Document(id=f"{a}{i}", text=f"{a} {a} {a} common word {a} common x{i}", metadata={})
        for a in ("red", "blue", "green", "black")
        for i in range(4)
    ]
    with pytest.warns(UserWarning, match=r"unresolved; raise subsample \(now 0\.2\)"):
        result = BootstrapConsensus(
            mfw_bands=[5], replicates=60, subsample=0.2, seed=1
        ).fit_transform(Corpus(documents=docs))
    assert result.values["consensus_clades"] == []
