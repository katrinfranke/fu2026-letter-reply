"""numbers.py: the LaTeX formatting of computed values, the text check, and (when it exists) the written numbers.json.

The full build needs the lab's result tree (``python -m fu2026_letter_reply.numbers``, ~40 s); here only its output is
checked. Set LETTER_MAIN_TEX / LETTER_LEGEND_TEX to the letter's main.tex and Figure1_legend.tex (the submitted version) to
check every entry's sentence against the text.
"""
import json
import os
from pathlib import Path

import pytest

from fu2026_letter_reply import numbers as N
from fu2026_letter_reply.paths import results


def test_formats():
    assert N.fx(1, True)(13.598) == "+13.6"
    assert N.fx(1, True)(-39.78) == "$-$39.8"
    assert N.fx(1, True)(0.01) == "+0.0"
    assert N.fx(2)(0.6059) == "0.61"
    assert N.fint(1330) == "1,330"
    assert N.fpct(0)(0.966) == "97"
    assert N.fpow(1.6e-23) == "10\\textsuperscript{-22}"
    assert N.fpow(2.1e-126) == "10\\textsuperscript{-125}"
    assert N.fsci(1)(8.34e-17) == "8.3 $\\times$ 10\\textsuperscript{-17}"
    assert N.fsci(0)(6.33e-5) == "6 $\\times$ 10\\textsuperscript{-5}"
    assert N.fbound("1")(0.9) == "1" and N.fbound("1")(1.4) == "1.4"
    assert N.fround10(0.621) == "60"


def test_entry_and_text_check():
    N.E.clear()
    N.R("main.x.a", 13.598, N.fx(1, True), "+13.6", "src", "gave +13.6\\% (95\\% CI")
    N.R("main.x.b", -0.85, N.fx(1, True), "$-$0.9", "src", "by $-$0.9\\%")
    N.L("main.x.c", "2--3", "lit", "2--3 times")
    assert N.E["main.x.a"]["match"] is True
    assert N.E["main.x.b"]["match"] is False and N.E["main.x.b"]["printed"] == "$-$0.8"
    assert N.E["main.x.c"]["match"] is None and N.E["main.x.c"]["kind"] == "literature"
    with pytest.raises(KeyError):
        N.L("main.x.c", "2--3", "lit", "2--3 times")
    text = "It gave +13.6\\%\n(95\\% CI 12.7--14.6) and by $-$0.9\\% or 2--3 times."
    assert N.check_text(N.E, text) == []
    assert N.check_text(N.E, "nothing") == [(k, "sentence not in the letter") for k in N.E]
    N.E.clear()


def _written():
    f = Path(os.environ.get("NUMBERS_JSON", results("numbers.json")))
    if not f.exists():
        pytest.skip(f"{f} not built (python -m fu2026_letter_reply.numbers)")
    return json.loads(f.read_text())


def test_written_json_is_consistent():
    E = _written()
    for k, e in E.items():
        assert set(e) >= {"value", "printed", "letter", "match", "kind", "source", "sentence"}, k
        assert e["kind"] in ("result", "parameter", "literature"), k
        assert k.split(".")[0] in ("main", "legend", "methods", "table1"), k
        assert e["match"] == (None if e["printed"] is None else e["printed"] == e["letter"]), k
        if e["kind"] == "literature":
            assert e["value"] is None, k


def test_written_json_against_letter():
    paths = [os.environ.get(v) for v in ("LETTER_MAIN_TEX", "LETTER_LEGEND_TEX", "LETTER_LEGEND_S1_TEX")]
    if not all(paths):
        pytest.skip("LETTER_MAIN_TEX / LETTER_LEGEND_TEX / LETTER_LEGEND_S1_TEX not set")
    E = _written()
    assert N.check_text(E, *(Path(p).read_text() for p in paths)) == []
