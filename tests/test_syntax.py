from fractions import Fraction

import pytest

from undoket.syntax import (
    Binary,
    Call,
    Cast,
    If,
    Index,
    Name,
    Not,
    Number,
    Phase,
    UndoketError,
    parse,
)


def body(expr):
    return (
        parse(f"fn f(a: u4, b: u4, c: bit, d: bit) -> bit {{ {expr} }}")
        .functions["f"]
        .result
    )


def show(e):
    match e:
        case Number():
            return str(e.value)
        case Name():
            return e.name
        case Not():
            return f"(not {show(e.operand)})"
        case Cast():
            return f"({show(e.operand)} as {e.type})"
        case Call():
            return f"{e.name}({', '.join(map(show, e.args))})"
        case Index():
            return f"{show(e.operand)}[{e.index}]"
        case If():
            return f"if {show(e.condition)} {{{show(e.yes)}}} else {{{show(e.no)}}}"
        case Binary():
            return f"({show(e.left)} {e.op} {show(e.right)})"


@pytest.mark.parametrize(
    "source, tree",
    [
        ("a - b - a", "((a - b) - a)"),
        ("a + 2 * b", "(a + (2 * b))"),
        ("a + b < b", "((a + b) < b)"),
        ("a < b & c", "((a < b) & c)"),
        ("not a == b & c", "((not (a == b)) & c)"),
        ("c | d ^ c & d", "(c | (d ^ (c & d)))"),
        ("not not c", "(not (not c))"),
        ("a + b as u8", "(a + (b as u8))"),
        ("a as u8 as u2", "((a as u8) as u2)"),
        ("(a + b) as u8", "((a + b) as u8)"),
        ("g(a, b + 1,)", "g(a, (b + 1))"),
        ("g()", "g()"),
        ("0x1F + 0b1_0", "(31 + 2)"),
        ("a + b << 2 < a", "(((a + b) << 2) < a)"),
        ("a[3] & (a as u8)[0]", "(a[3] & (a as u8)[0])"),
        ("a as u2.14", "(a as u2.14)"),
        ("mul(a, b) - 0.25", "(mul(a, b) - 1/4)"),
        ("if c { a } else { b } + 1", "(if c {a} else {b} + 1)"),
        ("if c { a } else if d { b } else { 1 }", "if c {a} else {if d {b} else {1}}"),
    ],
)
def test_expression_tree(source, tree):
    assert show(body(source)) == tree


def test_program_structure():
    program = parse(
        """
        // a comment
        const LIMIT: u6 = 41;
        fn tail(loss: u6,) -> bit {
            let x: u6 = loss; // another one
            let y = x;
            y >= LIMIT
        }
        """
    )
    assert [(c.name, str(c.type), c.line) for c in program.constants] == [
        ("LIMIT", "u6", 3)
    ]
    tail = program.functions["tail"]
    assert [(p.name, str(p.type)) for p in tail.params] == [("loss", "u6")]
    assert [(s.name, s.type and str(s.type), s.line) for s in tail.body] == [
        ("x", "u6", 5),
        ("y", None, 6),
    ]
    assert (str(tail.returns), tail.result.line) == ("bit", 7)


def test_function_with_phases_and_no_result():
    function = parse("fn f(x: u0.4) { let y = x;\n phase(y); phase(x); }").functions["f"]
    assert function.returns is None and function.result is None
    assert [type(s) is Phase for s in function.body] == [False, True, True]
    assert (str(function.params[0].type), function.body[1].line) == ("u0.4", 2)


def test_decimal_numbers_are_exact():
    assert body("0.1") == Number(Fraction(1, 10), 1)


@pytest.mark.parametrize(
    "source, line, message",
    [
        ("fn f() -> bit { 1 }\n$", 2, "unexpected character '$'"),
        ("fn f() -> bit {\n\n1 1 }", 3, "expected '}', found '1'"),
        ("fn f() -> bit { 1", 1, "expected '}', found end of file"),
        ("fn f(a: u4) -> bit { a < a < a }", 1, "comparisons do not chain"),
        ("fn f(a: u0) -> bit { 1 }", 1, "unknown type 'u0'"),
        ("fn f(a: int) -> bit { 1 }", 1, "unknown type 'int'"),
        ("fn f() -> bit { let let = 1; 1 }", 1, "expected a name, found 'let'"),
        ("fn return() -> bit { 1 }", 1, "expected a name, found 'return'"),
        ("fn f() -> bit { 1 }\nfn f() -> bit { 1 }", 2, "'f' is already defined"),
        ("fn f() -> bit { 12ab }", 1, "invalid number '12ab'"),
        ("fn f() -> bit { 0b12 }", 1, "invalid number '0b12'"),
        ("fn f() -> u4 { " + "1" * 5000 + " }", 1, "the number is too long"),
        ("fn f() -> u4 { " + "9" * 400 + ".5 }", 1, "the number is too long"),
        ("fn f(x: u99999999999) { }", 1, "unknown type 'u99999999999'"),
        ("fn f() -> bit { let u1.5 = 1; 1 }", 1, "expected a name, found 'u1.5'"),
        ("fn f(a: u4) -> bit { a[b] }", 1, "expected a whole number, found 'b'"),
        ("fn f(a: u4) -> u4 { a << 1.5 }", 1, "expected a whole number, found '1.5'"),
        ("fn f(a: u4) -> u4 { if a[0] { a } }", 1, "expected 'else', found '}'"),
        ("fn mul(a: u4) -> u4 { a }", 1, "expected a name, found 'mul'"),
        ("fn f(a: u0.4) { a }", 1, "expected '}', found 'a'"),
        ("fn f(a: u0.0) { }", 1, "unknown type 'u0.0'"),
        ("let x = 1;", 1, "expected 'fn' or 'const', found 'let'"),
        ("", 1, "the program has no functions"),
    ],
)
def test_errors_point_to_the_line(source, line, message):
    with pytest.raises(UndoketError) as error:
        parse(source)
    assert error.value.line == line
    assert message in str(error.value)


def test_deep_nesting_is_an_error_not_a_crash():
    with pytest.raises(UndoketError, match="nested too deeply"):
        parse("fn f() -> bit { " + "(" * 100_000 + "1" + ")" * 100_000 + " }")
