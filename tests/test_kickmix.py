import itertools

import kickmix as km
import numpy as np
import pytest

import undoket
from reference import random_program, run
from undoket.syntax import parse


def check(source, expected=None, name=None, **options):
    """Run a compiled function on every input in one batch and check everything."""
    program = parse(source)
    compiled = undoket.compile(source, "kickmix", name, **options)
    function = program.functions[name or list(program.functions)[-1]]
    inputs = list(itertools.product(*(range(2**p.type.width) for p in function.params)))
    # Every input runs several times, so a wrong phase cannot hide behind a lucky measurement.
    shots = inputs * -(-2048 // len(inputs))
    sim = km.Simulator(len(shots), counting_operations=True, seed=1)
    for i, (_, qubits) in enumerate(compiled.inputs):
        values = np.array([shot[i] for shot in shots])
        sim.write_across_shots(
            qubits, np.array([values >> k & 1 for k in range(len(qubits))]) == 1
        )
    sim.do(compiled.circuit)

    def read(qubits):
        return sum(
            sim.read_across_shots(q).astype(int) << k for k, q in enumerate(qubits)
        )

    truth = {args: run(program, function.name, args) for args in inputs}
    if expected is not None:
        assert [truth[args][0] for args in inputs] == [
            int(expected(*args)) for args in inputs
        ]
    if function.returns:
        assert read(compiled.output).tolist() == [truth[shot][0] for shot in shots]
    for i, (_, qubits) in enumerate(compiled.inputs):
        assert read(qubits).tolist() == [shot[i] for shot in shots], "an input changed"
    kept = {q.id for _, qubits in compiled.inputs for q in qubits} | {
        q.id for q in compiled.output
    }
    for i in set(range(compiled.circuit.num_qubits)) - kept:
        assert not sim.read_across_shots(km.q(i)).any(), f"temporary q{i} is not clean"
    if any(turns for _, turns in truth.values()):
        half_turns = [sim.read_shot_phase(i) for i in range(len(shots))]
        assert half_turns == [2 * truth[shot][1] for shot in shots]
    else:
        assert not sim.read_phase_flipped_across_shots().any(), "a phase is left"

    mean = sim.operation_statistics().num_toffoli_like / len(shots)
    total = sum(line.toffoli for line in compiled.cost.values())
    assert mean == pytest.approx(total, abs=0.2 + 0.02 * total)
    assert (
        max(line.qubits for line in compiled.cost.values()) == compiled.circuit.num_qubits
    )
    return compiled


BINARY = {
    "a + b": lambda a, b, n: (a + b) % 2**n,
    "a - b": lambda a, b, n: (a - b) % 2**n,
    "a == b": lambda a, b, n: a == b,
    "a != b": lambda a, b, n: a != b,
    "a < b": lambda a, b, n: a < b,
    "a <= b": lambda a, b, n: a <= b,
    "a > b": lambda a, b, n: a > b,
    "a >= b": lambda a, b, n: a >= b,
}


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("expr", BINARY)
def test_two_variables(expr, n):
    returns = f"u{n}" if expr[2] in "+-" else "bit"
    check(
        f"fn f(a: u{n}, b: u{n}) -> {returns} {{ {expr} }}",
        lambda a, b: BINARY[expr](a, b, n),
    )


@pytest.mark.parametrize(
    "n, k", [(1, 0), (1, 1), (3, 5), (8, 0), (8, 1), (8, 41), (8, 128), (8, 255)]
)
@pytest.mark.parametrize("expr", BINARY)
def test_variable_and_constant(expr, n, k):
    returns = f"u{n}" if expr[2] in "+-" else "bit"
    left, right = expr.replace("b", str(k)), expr.replace("a", str(k))
    check(f"fn f(a: u{n}) -> {returns} {{ {left} }}", lambda a: BINARY[expr](a, k, n))
    check(f"fn f(b: u{n}) -> {returns} {{ {right} }}", lambda b: BINARY[expr](k, b, n))


@pytest.mark.parametrize("k", [0, 1, 3, 5, 100, 255])
def test_constant_product(k):
    check(f"fn f(a: u8) -> u8 {{ {k} * a }}", lambda a: k * a % 256)


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("a & b", lambda a, b: a & b),
        ("a | b", lambda a, b: a | b),
        ("a ^ b", lambda a, b: a ^ b),
        ("not a", lambda a, b: 1 - a),
        ("a == b", lambda a, b: a == b),
        ("a & a", lambda a, b: a),
    ],
)
def test_bits(expr, expected):
    check(f"fn f(a: bit, b: bit) -> bit {{ {expr} }}", expected)


@pytest.mark.parametrize(
    "source",
    [
        # the same qubits on both sides, also at shifted positions
        "fn f(x: u6) -> bit { 2 * x == x }",
        "fn f(x: u6) -> bit { 2 * x < x }",
        "fn f(x: u6) -> u6 { 2 * x - x }",
        "fn f(x: u6) -> u6 { x + x + x }",
        "fn f(x: u4, y: u4) -> bit { x + y == 2 * x }",
        # results that need no operation, or share one
        "fn f(x: u4) -> u4 { x }",
        "fn f() -> u4 { 5 }",
        "fn f(x: u4) -> u4 { 15 - x }",
        "fn f(x: u4, y: u4) -> u6 { (x + y) as u6 }",
        "fn f(x: u4, y: u4) -> u2 { (x + y) as u2 }",
        "fn f(x: u3, y: u3) -> u6 { let s = x + y; (s as u6) * 9 }",
        # widths
        "fn f(x: u3, y: bit) -> u5 { x as u5 + y as u5 }",
        "fn f(x: u2, y: u6) -> bit { x as u6 < y }",
        "fn f(x: u1) -> u1 { x + 1 }",
    ],
)
def test_awkward_programs(source):
    check(source)


@pytest.mark.parametrize(
    "source",
    [
        "fn f(x: u4, y: u4) -> u4 { x * y }",
        "fn f(x: u4, y: u4) -> u8 { (x as u8) * (y as u8) }",
        "fn f(x: u0.4, y: u1.3) -> u1.5 { mul(x, y) }",
        "fn f(x: u4) -> u8 { mul(x, x) }",
        "fn f(x: u7) -> u14 { square(x) }",
        "fn f(x: u1.7) -> u2.6 { square(x) }",
        # the cut falls between the terms of one row and their carry
        "fn f(x: u0.7) -> u0.5 { square(x) }",
        "fn f(x: u0.7) -> u0.6 { square(x) }",
        "fn f(x: u6, c: bit) -> u6 { if c { x } else { x + 7 } }",
        "fn f(x: u6, c: bit) -> u6 { let y = x + 7; if c { roll(y, 2) } else { y } }",
        "fn f(x: u6, c: bit) -> u6 { let y = (x as u4 as u6) + 3; if c { y << 2 } else { y } }",
        "fn f(x: u5) -> u5 { let y = if x[4] { roll(x, 2) } else { x }; y }",
        # y is c and not c, so the roll swaps a bit with its own negation
        "fn f(c: bit, d: bit) -> u2 { let y = if c { 1 } else { 2 as u2 }; "
        "if d { roll(y, 1) } else { y } }",
        "fn f(x: u3.4) { phase(x); }",
        "fn f(x: u0.4, y: u0.4) { phase(x + y); phase(0.0625 - y); }",
        "fn f(x: u0.4, y: u0.4) -> bit { let z = x + y; phase(z); z < 0.5 }",
        "fn f(x: u1, c: bit) -> bit { c ^ bits(x) }",
        # calls with a phase of their own, also inside a phase and in a branch that is not taken
        "fn g(x: u0.3) -> u0.3 { phase(x); x + 0.125 } fn f(x: u0.3) { phase(g(g(x))); }",
        "fn g(x: u0.3) -> u0.3 { phase(x); x } fn f(x: u0.3, c: bit) -> u0.3 "
        "{ if c { g(x) } else { 0.5 } }",
        "fn g(x: u4) -> u4 { phase(0.25 as u0.2); x + 1 } const C: u4 = g(g(2)); "
        "fn h(x: u4) -> u4 { x + C } fn f(x: u4) -> u4 { h(h(x)) }",
    ],
)
def test_version_two(source):
    check(source)


def test_a_dead_parameter_is_reused_in_place():
    """y is not read again, so x + y takes its place: 12 inputs and 2 carries."""
    source = "fn f(x: u4, y: u4, z: u4) { let s = x + y; let t = s + z; phase(bits(t) as u0.4); }"
    compiled = check(source, reuse=True)
    assert compiled.circuit.num_qubits == 14


def test_a_conditional_roll_is_done_in_place():
    """x is not read again, so its own qubits are swapped: two lanes of three bits."""
    source = "fn f(x: u0.6, c: bit) { phase(if c { roll(x, 2) } else { x }); }"
    compiled = check(source, reuse=True)
    assert compiled.circuit.num_qubits == 7
    assert sum(line.toffoli for line in compiled.cost.values()) == 2 * 2 * 2


def test_calls_and_constants():
    check(
        """
        const LIMIT: u6 = 41;
        fn loss(x: u4, y: u4) -> u6 { 3 * (x as u6) + 2 * (y as u6) }
        fn tail(x: u4, y: u4) -> bit { loss(x, y) >= LIMIT }
        """,
        lambda x, y: (3 * x + 2 * y) % 64 >= 41,
    )


@pytest.mark.parametrize("seed", range(400))
def test_random_programs(seed):
    check(random_program(seed))


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("seed", range(400, 600))
def test_random_programs_with_and_without_reuse(seed, reuse):
    check(random_program(seed), reuse=reuse)


@pytest.mark.parametrize(
    "source, toffoli",
    [
        # an addition is uncomputed for free, so a temporary costs the same as a result
        ("fn f(a: u8, b: u8) -> u8 { a + b }", 7),
        ("fn f(a: u8, b: u8) -> bit { a < b }", 8),
        ("fn f(a: u8, b: u8) -> bit { a == b }", 7),
        # 7 for the sum, 7 for the comparison with a constant
        ("fn f(a: u8, b: u8) -> bit { a + b >= 41 }", 14),
    ],
)
def test_toffoli_count(source, toffoli):
    cost = undoket.compile(source, "kickmix").cost
    assert sum(line.toffoli for line in cost.values()) == toffoli


def test_cost_is_reported_by_source_line():
    cost = undoket.compile(
        "fn f(a: u4, b: u4) -> bit {\n let s = a + b;\n let t = s < a;\n t & b == 3 }",
        "kickmix",
    ).cost
    # the comparison is uncomputed with probability 1/2: 4 + (4 - 1) / 2
    assert {line: c.toffoli for line, c in cost.items() if c.toffoli} == {
        2: 3,
        3: 5.5,
        4: 5,
    }


def test_cost_includes_a_line_that_writes_straight_to_the_output():
    cost = undoket.compile("fn f(a: u4, b: u4) -> u4 {\n a + b }", "kickmix").cost
    assert {line: (c.qubits, c.toffoli) for line, c in cost.items()} == {
        1: (12, 0),
        2: (12, 3),
    }
