import hashlib
import os
import subprocess
import sys
import textwrap

import pytest

from dfgx.io.tgf import (TGFError, canonical_tgf, model_hash, parse_tgf, parse_tgf_sequence, read_tgf,
                         read_tgf_sequence, write_tgf)
from dfgx.model import DFG

SAMPLE = textwrap.dedent("""\
    0 |>
    1 B
    2 A
    3 []
    #
    2 3 5.0
    0 1 7
    1 2 2
    0 2 3
    2 2 4
    1 3 1
    """)


def names(dfg):
    return [(e.from_vertex.name, e.to_vertex.name, e.weight) for e in dfg.edges]


def test_parse_orders_vertices_by_file_and_edges_like_ref1():
    dfg, rep = parse_tgf(SAMPLE)
    assert [v.name for v in dfg.vertices] == ["|>", "B", "A", "[]"]
    # [1] sorts edges by (source name, target name) after reading
    assert names(dfg) == [("A", "A", 4), ("A", "[]", 5), ("B", "A", 2), ("B", "[]", 1),
                          ("|>", "A", 3), ("|>", "B", 7)]
    assert rep.n_vertex_lines == 4 and rep.n_edge_lines == 6
    assert rep.self_loops == (("A", "A", 4),) and rep.n_duplicate_lines == 0
    assert rep.start_names == ("|>",) and rep.end_names == ("[]",)


def test_names_are_trimmed_like_ref1():
    text = "  1 W_Shortened completion   \n2  lead\n3 a b  c\n#\n1 2 1\n2 3 1\n"
    dfg, _ = parse_tgf(text)
    # line trimmed, split at the first space: inner spaces kept, a second leading space kept
    assert [v.name for v in dfg.vertices] == ["W_Shortened completion", " lead", "a b  c"]


@pytest.mark.parametrize("weight, expected", [("27", 27), ("27.0", 27), ("2.7E1", 27), ("0", 0)])
def test_integer_weights(weight, expected):
    dfg, _ = parse_tgf(f"1 a\n2 b\n#\n1 2 {weight}\n")
    assert dfg.edges[0].weight == expected and isinstance(dfg.edges[0].weight, int)


@pytest.mark.parametrize("weight", ["2.5", "-1", "abc", "nan", "inf"])
def test_bad_weights(weight):
    with pytest.raises(TGFError):
        parse_tgf(f"1 a\n2 b\n#\n1 2 {weight}\n")


def test_repeated_edge_lines():
    text = "1 a\n2 b\n3 c\n#\n1 2 3\n2 3 1\n1 2 3.0\n1 2 3\n"
    dfg, rep = parse_tgf(text)
    assert names(dfg) == [("a", "b", 3), ("b", "c", 1)]
    assert rep.duplicate_lines == (("a", "b", 3), ("a", "b", 3)) and rep.n_edge_lines == 4
    assert parse_tgf_sequence(text) == [("a", "b", 3), ("b", "c", 1), ("a", "b", 3), ("a", "b", 3)]
    with pytest.raises(TGFError, match="weights 3 and 4"):
        parse_tgf("1 a\n2 b\n#\n1 2 3\n1 2 4\n")


@pytest.mark.parametrize("text, message", [
    ("1 a\n1 b\n#\n", "defined twice"),
    ("1 a\n2 a \n#\n", "both name"),
    ("1 a\n#\n1 2 3\n", "unknown vertex id"),
    ("1 a\n2 b\n#\n1 2\n", "expected"),
    ("1 a\n2 b\n#\n1 2 3 4\n", "expected"),
    ("1 a\n2 b\n", "no '#'"),
    ("1\n#\n", "without a name"),
])
def test_malformed(text, message):
    with pytest.raises(TGFError, match=message):
        parse_tgf(text)


@pytest.mark.parametrize("eol", ["\n", "\r\n", "\r"])
def test_line_endings_and_bom(tmp_path, eol):
    p = tmp_path / "g.tgf"
    p.write_bytes(("﻿" + SAMPLE.replace("\n", eol)).encode("utf-8"))
    dfg, _ = read_tgf(p)
    assert names(dfg) == names(parse_tgf(SAMPLE)[0])
    assert read_tgf_sequence(p)[0] == ("A", "[]", 5)


def test_canonical_format():
    dfg, _ = parse_tgf(SAMPLE)
    text = canonical_tgf(dfg)
    assert text == ("1 A\n2 B\n3 []\n4 |>\n#\n"
                    "1 1 4\n1 3 5\n2 1 2\n2 3 1\n4 1 3\n4 2 7\n")
    assert model_hash(dfg) == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_canonical_bytes_do_not_depend_on_input_order():
    head, edges = SAMPLE.split("#\n")
    vlines = head.strip().split("\n")
    shuffled = "\n".join(reversed(vlines)) + "\n#\n" + "\n".join(reversed(edges.strip().split("\n"))) + "\n"
    renumbered = shuffled.replace("0 |>", "9 |>").replace("0 1 7", "9 1 7").replace("0 2 3", "9 2 3")
    a, _ = parse_tgf(SAMPLE)
    b, _ = parse_tgf(renumbered)
    assert canonical_tgf(a) == canonical_tgf(b) and model_hash(a) == model_hash(b)


def test_round_trip(tmp_path):
    dfg, _ = parse_tgf(SAMPLE)
    p = tmp_path / "sub" / "model.tgf"
    h = write_tgf(dfg, p)
    assert h == model_hash(dfg) and p.read_bytes() == canonical_tgf(dfg).encode("utf-8")
    again, rep = read_tgf(p)
    assert again.same_graph(dfg) and rep.n_duplicate_lines == 0
    assert canonical_tgf(again) == canonical_tgf(dfg)
    assert [f.name for f in p.parent.iterdir()] == ["model.tgf"]      # no temporary file left


def test_unwritable_graphs(tmp_path):
    with pytest.raises(TGFError, match="read back"):
        canonical_tgf(DFG.from_tuples([("a ", "b", 1)]))
    with pytest.raises(TGFError, match="read back"):
        canonical_tgf(DFG.from_tuples([("a\nb", "c", 1)]))
    with pytest.raises(TGFError, match="'#'"):
        canonical_tgf(DFG.from_tuples([("#", "c", 1)]))
    with pytest.raises(TGFError, match="two weights"):
        canonical_tgf(DFG.from_tuples([("a", "b", 1), ("a", "b", 2)]))
    with pytest.raises(TGFError):
        write_tgf(DFG.from_tuples([("a", "b", 1), ("a", "b", 2)]), tmp_path / "x.tgf")
    assert not list(tmp_path.iterdir())


def test_repeated_equal_edges_are_written_once():
    dfg = DFG.from_tuples([("a", "b", 1), ("a", "b", 1)])
    assert canonical_tgf(dfg) == "1 a\n2 b\n#\n1 2 1\n"


def test_model_hash_does_not_depend_on_hash_seed(repo_root):
    code = ("from dfgx.io.tgf import read_tgf, model_hash; import sys; "
            "print(model_hash(read_tgf(sys.argv[1])[0]))")
    path = str(repo_root / "data/dfgs/real-life/Sepsis-Cases-Event-Log-full.tgf")
    hashes = set()
    for seed in ("0", "1", "12345", "random"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        out = subprocess.run([sys.executable, "-c", code, path], env=env, capture_output=True, text=True, check=True)
        hashes.add(out.stdout.strip())
    assert len(hashes) == 1
