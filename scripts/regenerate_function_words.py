#!/usr/bin/env python3
"""Regenerate resources/languages/<lang>/function_words.txt from UD CoNLL-U treebanks.

Usage:
    python scripts/regenerate_function_words.py --lang tr \
        --treebank path/to/UD_Turkish-BOUN \
        --out src/bitig/resources/languages/tr/function_words.txt

Reads local UD treebanks (download them first), takes all tokens tagged with closed-class UPOS
(DET PRON ADP CCONJ SCONJ AUX PART), counts lowercased frequencies and writes the top N, ties in
alphabetical order. A header comment records source + generation date.

The bundled tr, de, es and fr lists were edited by hand after generation; each file's header says
how. Regenerating one discards those edits, among them the contractions (im, del, au), which are
never counted here because multi-word tokens are read by their parts. For the same reason a new
Turkish list again contains suffixes and copula fragments (di, dir, tim), which were removed by hand.
"""

from __future__ import annotations

import argparse
import datetime as dt
import subprocess
from collections import Counter
from pathlib import Path

from bitig.plumbing.textnorm import fold_lower

_CLOSED_UPOS = {"DET", "PRON", "ADP", "CCONJ", "SCONJ", "AUX", "PART"}


def parse_conllu(path: Path) -> list[tuple[str, str]]:
    """Yield (form, upos) pairs from a CoNLL-U file. Skips comments + multi-word tokens."""
    out = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 10:
                continue
            idx = fields[0]
            if "-" in idx or "." in idx:
                continue  # multi-word token range or empty node
            form, upos = fields[1], fields[3]
            out.append((form, upos))
    return out


def count_closed_class(treebank_dir: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    for f in sorted(treebank_dir.glob("*.conllu")):
        for form, upos in parse_conllu(f):
            if upos in _CLOSED_UPOS:
                counts[fold_lower(form)] += 1
    return counts


def write_list(
    out_path: Path,
    counts: Counter[str],
    n: int,
    lang: str,
    source: str,
) -> int:
    """Write the header and the top ``n`` words; return the number of words written."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    header = [
        f"# Function-word list for {lang} — top {n} closed-class tokens by frequency",
        f"# UPOS filter: {sorted(_CLOSED_UPOS)}",
        f"# Source treebank(s): {source}",
        f"# Generated: {dt.date.today().isoformat()} by scripts/regenerate_function_words.py @ {commit}",
    ]
    # Ties broken by word, not by the order the treebank files were read in.
    top = sorted(counts, key=lambda w: (-counts[w], w))[:n]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join([*header, "", *top]) + "\n", encoding="utf-8")
    return len(top)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--treebank", required=True, type=Path, nargs="+")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    merged: Counter[str] = Counter()
    names = []
    for tb in args.treebank:
        if not any(tb.glob("*.conllu")):
            ap.error(f"no .conllu files in {tb}")
        merged.update(count_closed_class(tb))
        names.append(tb.name)

    if not merged:
        ap.error("no closed-class tokens found in the given treebank(s)")

    written = write_list(args.out, merged, args.n, args.lang, source=" + ".join(names))
    print(f"Wrote {written} tokens to {args.out}")


if __name__ == "__main__":
    main()
