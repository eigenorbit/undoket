import pytest

from undoket.ir import lower
from undoket.syntax import UndoketError, parse


def lowered(source, name=None):
    return lower(parse(source), name)


def kinds(source):
    return [op.kind for op in lowered(source).ops]


def constant(source):
    """The value of a function whose result folds to a constant."""
    function = lowered(source)
    assert function.ops == ()
    assert all(lit.id == -1 for lit in function.result)
    return sum(lit.neg << i for i, lit in enumerate(function.result))


@pytest.mark.parametrize(
    "expr, value",
    [
        ("3 + 6", 1),
        ("3 - 6", 5),
        ("3 * 7", 5),
        ("7", 7),
        ("(3 as u3 < 6) as u3", 1),
        ("(3 as u3 >= 6) as u3", 0),
        ("(3 as u3 != 6 & not 1 as u3 > 2) as u3", 1),
        ("(1 ^ 1 | 1) as u3", 1),
        ("C + 0b1", 3),
        ("9 as u8 as u3", 1),
        ("x - x", 0),
        ("(x == x) as u3", 1),
        ("(x < x) as u3", 0),
        ("(x <= x) as u3", 1),
        ("(b & not b) as u3", 0),
        ("(b ^ b) as u3", 0),
    ],
)
def test_constants_fold(expr, value):
    constants = "const D: u3 = 3; const C: u3 = D - 1;"
    assert constant(f"{constants} fn f(x: u3, b: bit) -> u3 {{ {expr} }}") == value


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("x + x", []),
        ("4 * x", []),
        ("x + 0", []),
        ("(not x < y) as u8", ["carry"]),
        ("3 * x", ["add"]),
        ("x + y + (y + x)", ["add"]),
    ],
)
def test_free_and_shared_operations(expr, expected):
    assert kinds(f"fn f(x: u8, y: u8) -> u8 {{ {expr} }}") == expected


@pytest.mark.parametrize(
    "expr, value",
    [
        ("0.75", 0b0_1100),
        ("0.7", 0b0_1011),
        ("1 + 0.5", 0b1_1000),
        ("(1.5 as u2.6) as u1.4", 0b1_1000),
        ("mul(1.5 as u1.1, 0.75 as u0.2)", 0b1_0010),
        ("square(1.25 as u1.2)", 0b1_1001),
        ("bits(19 as u5)", 19),
        ("if 1 { 0.5 } else { x }", 8),
        ("(if (5 as u3)[2] { 1 } else { 0 }) >> 2", 4),
        ("roll(0.0625, 2)", 4),
        ("roll(1, 2)", 1),
    ],
)
def test_fixed_point_constants_fold(expr, value):
    assert constant(f"fn f(x: u1.4) -> u1.4 {{ {expr} }}") == value


def test_a_table_of_constants_costs_one_and_gate():
    source = """
    fn f(x: u2) -> u0.17 {
        if x[1] { if x[0] { 0.49609891 } else { 0.33261112 } }
        else if x[0] { 0.14876762 } else { 0.99994132 }
    }
    """
    assert sum(op.kind != "add" for op in lowered(source).ops) == 1


def test_unused_operations_are_dropped():
    assert kinds("fn f(x: u4, y: u4) -> u4 { let z = x + y; x }") == []


def test_calls_are_inlined_with_the_line_of_the_callee():
    function = lowered(
        "fn f(x: u4) -> u4 {\n g(x, 3) }\nfn g(a: u4, b: u4) -> u4 {\n a + b }", "f"
    )
    assert [(op.kind, op.line) for op in function.ops] == [("add", 4)]


def test_the_last_function_is_the_default():
    assert lowered("fn a() -> bit { 1 } fn b() -> bit { 1 }").name == "b"


@pytest.mark.parametrize(
    "source, line, message",
    [
        ("fn f(x: u4) -> u4 {\n y }", 2, "unknown name 'y'"),
        ("fn f(x: u4) -> u4 {\n g(x) }", 2, "unknown function 'g'"),
        ("fn f(x: u4) -> u4 {\n f(x) }", 2, "'f' calls itself"),
        ("fn f(x: u4) -> u4 { g(x) }\nfn g(x: u4) -> u4 { f(x) }", 2, "calls itself"),
        (
            "fn g(x: u4) -> u4 { x }\nfn f() -> u4 { g() }",
            2,
            "'g' takes 1 argument, got 0",
        ),
        ("fn f(x: u4, y: u5) -> u5 {\n x + y }", 2, "expected u4, found u5"),
        ("fn f(x: u4) -> u5 {\n x }", 2, "expected u5, found u4"),
        ("fn f(x: u1) -> bit {\n x }", 2, "expected bit, found u1"),
        ("fn f(x: u4) -> u4 {\n x & x }", 2, "'&' needs bit operands, found u4"),
        ("fn f(x: u4) -> bit {\n not x }", 2, "expected bit, found u4"),
        ("fn f(x: bit) -> bit {\n x + x }", 2, "'+' needs uN operands, found bit"),
        ("fn f(x: bit) -> bit {\n x < x }", 2, "'<' needs uN operands, found bit"),
        ("fn f(x: u4) -> u4 {\n x + 16 }", 2, "16 does not fit in u4"),
        ("fn f(x: bit) -> bit {\n x & 2 }", 2, "2 does not fit in bit"),
        ("fn f() -> bit {\n 1 < 2 }", 2, "cannot find the type of 1"),
        ("fn f() -> bit {\n let x = 1; 1 }", 2, "cannot find the type of 1"),
        ("fn f(x: u4) -> u4 {\n let x = x; x }", 2, "'x' is already defined"),
        ("fn f(x: u4,\n x: u4) -> u4 { x }", 2, "'x' is already defined"),
        ("const x: u4 = 1;\nfn f(x: u4) -> u4 { x }", 2, "'x' is already defined"),
        (
            "const x: u4 = 1;\nconst x: u4 = 1; fn f() -> bit { 1 }",
            2,
            "'x' is already defined",
        ),
        ("fn f(x: u4) -> bit {\n x as bit }", 2, "cannot cast to bit"),
        ("fn f(x: u2.2) -> u2.2 {\n x * x }", 2, "'*' needs uN operands, found u2.2"),
        (
            "fn f(x: u4) -> bit {\n mul(x, x) == mul(x, x) }",
            2,
            "cannot find the type of mul",
        ),
        ("fn f(x: u4) -> bit {\n mul(x, x) }", 2, "'mul' gives a number, not a bit"),
        ("fn f(x: u4) -> u4 {\n mul(x, 3) }", 2, "cannot find the type of 3"),
        ("fn f(x: u4) -> u4 {\n mul(x) }", 2, "'mul' takes 2 arguments, got 1"),
        ("fn f(x: u4) -> u1.4 {\n bits(x) }", 2, "u4 has 4 bits, u1.4 has 5"),
        ("fn f(x: u4) -> bit {\n x[4] }", 2, "u4 has no bit 4"),
        ("fn f(x: u4) -> u4 {\n roll(x, 5) }", 2, "cannot roll u4 by 5"),
        ("fn f(x: u4) -> u4 {\n x + 0.5 }", 2, "0.5 does not fit in u4"),
        ("fn f(x: u0.4) -> u0.4 {\n x + 0.99 }", 2, "0.99 does not fit in u0.4"),
        ("fn f(x: u4) -> u4 {\n if x { x } else { x } }", 2, "expected bit, found u4"),
        (
            "fn f(x: u4, y: u5) -> u4 {\n if x[0] { x } else { y } }",
            2,
            "expected u4, found u5",
        ),
        ("fn f(x: u4) {\n phase(x); }", 2, "a phase needs fraction bits, found u4"),
        ("fn f(x: u4) {\n phase(0.5); }", 2, "cannot find the type of 0.5"),
        ("fn g(x: u4) { }\nfn f(x: u4) -> u4 { g(x) }", 2, "'g' returns nothing"),
        ("fn bad() -> u4 {\n z }\nfn f() -> bit { 1 }", 2, "unknown name 'z'"),
    ],
)
def test_errors(source, line, message):
    with pytest.raises(UndoketError) as error:
        lowered(source)
    assert message in str(error.value)
    assert error.value.line == line


def test_unknown_function_name():
    with pytest.raises(UndoketError, match="no function 'g'"):
        lowered("fn f() -> bit { 1 }", "g")


def test_deep_expression_is_an_error_not_a_crash():
    with pytest.raises(UndoketError, match="nested too deeply"):
        lowered("fn f(x: u4) -> u4 { x" + " + x" * 100_000 + " }")


@pytest.mark.parametrize(
    "expr, widths",
    [
        # the carry out of the narrow part is the last bit that can be 1
        ("a as u8 + b as u8", [4]),
        # a negative difference repeats its sign bit
        ("a as u8 - b as u8", [4]),
        # high bits that nobody reads are not computed
        ("(x + y) as u2 as u8", [2]),
        # disjoint fields never carry, so joining them is free
        ("16 * x + (y as u4 as u8)", []),
    ],
)
def test_sums_are_as_narrow_as_possible(expr, widths):
    function = lowered(f"fn f(a: u3, b: u3, x: u8, y: u8) -> u8 {{ {expr} }}")
    assert [len(op.out) for op in function.ops] == widths


def test_a_comparison_starts_above_the_highest_equal_pair():
    (op,) = lowered("fn f(x: u8, y: u8) -> bit { x <= 16 * y + (x as u4 as u8) }").ops
    assert (op.kind, len(op.args[0])) == ("carry", 4)
