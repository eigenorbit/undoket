import kickmix as km
import pytest

import undoket
from undoket.cli import main


SOURCE = """const LIMIT: u6 = 41;

fn tail(x: u6, y: u6) -> bit {
    let loss = x + y;
    loss >= LIMIT
}

fn other(x: u6) -> u6 { x + 1 }
"""


@pytest.fixture
def program(tmp_path):
    path = tmp_path / "tail.undo"
    path.write_text(SOURCE)
    return path


def test_build_writes_the_circuit(program, tmp_path):
    out = tmp_path / "tail.kmx"
    assert (
        main(
            ["build", str(program), "--target", "kickmix", "-o", str(out), "--fn", "tail"]
        )
        == 0
    )
    assert km.Circuit.from_file(out) == undoket.compile(SOURCE, "kickmix", "tail").circuit


def test_cost_shows_every_line_and_the_total(program, capsys):
    assert main(["cost", str(program), "--fn", "tail"]) == 0
    rows = [line.split(maxsplit=3) for line in capsys.readouterr().out.splitlines()]
    assert rows == [
        ["line", "qubits", "Toffoli", "source"],
        ["3", "13", "0", "fn tail(x: u6, y: u6) -> bit {"],
        ["4", "19", "5", "let loss = x + y;"],
        ["5", "23", "5", "loss >= LIMIT"],
        ["total", "23", "10"],
    ]


def test_cost_shows_the_right_line_after_odd_line_breaks(tmp_path, capsys):
    path = tmp_path / "f.undo"
    path.write_text(
        "// \f and \u2028\nfn f(x: u4, y: u4) -> u4 {\n x + y }", encoding="utf-8"
    )
    assert main(["cost", str(path)]) == 0
    assert capsys.readouterr().out.splitlines()[2].endswith("3  x + y }")


@pytest.mark.parametrize("target", ["kickmix", "eigenkit"])
def test_an_output_that_cannot_be_written_is_an_error(program, tmp_path, capsys, target):
    out = tmp_path / "missing" / "f.out"
    assert main(["build", str(program), "--target", target, "-o", str(out)]) == 1
    assert "No such file" in capsys.readouterr().err


@pytest.mark.parametrize(
    "text, message",
    [("fn f() -> u4 {\n x }", "bad.undo: line 2: unknown name 'x'"), (None, "bad.undo")],
)
def test_errors_go_to_stderr(tmp_path, capsys, text, message):
    path = tmp_path / "bad.undo"
    if text is not None:
        path.write_text(text)
    assert main(["cost", str(path)]) == 1
    captured = capsys.readouterr()
    assert message in captured.err and captured.out == ""
    assert "Traceback" not in captured.err
