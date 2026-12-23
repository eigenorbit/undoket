import itertools
import runpy

import kickmix as km
import numpy as np
import pytest
from eigenkit import Circuit, CircuitBuilder

import undoket
from reference import evaluate, random_program, run
from test_kickmix import BINARY
from undoket.cli import main
from undoket.syntax import parse


def table(source):
    """The inputs of the last function, most significant parameter first, and its values."""
    program = parse(source)
    function = list(program.functions.values())[-1]
    inputs = list(itertools.product(*(range(2**p.type.width) for p in function.params)))
    return inputs, [evaluate(program, function.name, args) or 0 for args in inputs]


def phases(source):
    program = parse(source)
    return [
        float(run(program, list(program.functions)[-1], args)[1])
        for args in table(source)[0]
    ]


def check(source):
    """Follow every basis state through the X, CNOT and MCX gates."""
    inputs, expected = table(source)
    compiled = undoket.compile(source, "eigenkit")
    spec = compiled.circuit.build()
    state = np.zeros((spec.n_qubits, len(inputs)), dtype=bool)
    for i, (_, qubits) in enumerate(compiled.inputs):
        for k, q in enumerate(qubits):
            state[q] = [args[i] >> k & 1 for args in inputs]
    want = state.copy()
    for k, q in enumerate(compiled.output):
        want[q] = [value >> k & 1 for value in expected]
    turns = np.zeros(len(inputs))
    for gate in spec.gates:
        if gate.name == "PhaseShift":
            turns += state[gate.qubits[0]] * gate.params[0].value / (2 * np.pi)
            continue
        assert gate.name in ("X", "CNOT", "MCX") and len(set(gate.qubits)) == len(
            gate.qubits
        )
        *controls, target = gate.qubits
        state[target] ^= state[controls].all(axis=0)
    assert (state == want).all()
    np.testing.assert_allclose(
        np.exp(2j * np.pi * (turns - phases(source))), 1, atol=1e-9
    )
    return compiled


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("expr", BINARY)
def test_statevector_of_all_inputs_at_once(expr, n):
    returns = f"u{n}" if expr[2] in "+-" else "bit"
    source = f"fn f(a: u{n}, b: u{n}) -> {returns} {{ {expr} }}"
    _, values = table(source)
    compiled = check(source)
    size = compiled.circuit.n_qubits
    prepare = CircuitBuilder(size)
    for q in range(2 * n):
        prepare.h(q)
    state = Circuit([prepare, compiled.circuit]).statevector(np.zeros(0))
    expected = np.zeros(2**size)
    for i, value in enumerate(values):  # inputs first, temporaries 0, the result last
        expected[(i << (size - 2 * n)) + value] = 2.0**-n
    np.testing.assert_allclose(state, expected, atol=1e-12)


@pytest.mark.parametrize("k", [0, 1, 41, 128, 255])
@pytest.mark.parametrize("expr", BINARY)
def test_variable_and_constant(expr, k):
    returns = "u8" if expr[2] in "+-" else "bit"
    check(f"fn f(a: u8) -> {returns} {{ {expr.replace('b', str(k))} }}")
    check(f"fn f(b: u8) -> {returns} {{ {expr.replace('a', str(k))} }}")


@pytest.mark.parametrize("seed", range(400))
def test_random_programs(seed):
    check(random_program(seed))


def test_statevector_of_a_phase():
    source = "fn f(x: u0.3, y: u0.3) { phase(x + y); }"
    compiled = check(source)
    size = compiled.circuit.n_qubits
    prepare = CircuitBuilder(size)
    for q in range(6):
        prepare.h(q)
    state = Circuit([prepare, compiled.circuit]).statevector(np.zeros(0))
    expected = np.zeros(2**size, dtype=complex)
    expected[:: 2 ** (size - 6)] = np.exp(2j * np.pi * np.array(phases(source))) / 8
    np.testing.assert_allclose(state, expected, atol=1e-12)


def test_bit_order_of_both_backends():
    """x == 1 reads the least significant bit: qubit 0 in kickmix, the last one in eigenkit."""
    source = "fn f(x: u3, y: u2) -> bit { x == 1 & y == 2 }"
    little = undoket.compile(source, "kickmix")
    sim = km.Simulator(1)
    for q in (0, 4):  # x = 1 is qubit 0, y = 2 is the second qubit of y
        sim.write_across_shots(km.q(q), 1)
    sim.do(little.circuit)
    assert [q.id for q in little.output] == [5]
    assert sim.read_across_shots(km.q(5)).all()

    big = undoket.compile(source, "eigenkit")
    size = big.circuit.n_qubits
    prepare = CircuitBuilder(size).x(2).x(3)  # x = 001, y = 10
    probabilities = Circuit([prepare, big.circuit]).probabilities(np.zeros(0))
    assert big.output == (size - 1,)
    assert probabilities[(0b00110 << (size - 5)) + 1] == pytest.approx(1)


def test_temporaries_that_are_no_longer_needed_are_reused():
    source = """
    fn tail(x1: u4, x2: u4) -> bit { 3 * (x1 as u7) + 2 * (x2 as u7) >= 41 }
    """
    # 8 input qubits, 6 for the loss without its lowest bit, which is that of x1, and the result
    assert check(source).circuit.n_qubits == 15


def test_an_empty_function_has_an_idle_qubit():
    assert check("fn f() { }").circuit.n_qubits == 1


def test_a_conditional_roll_is_done_in_place():
    source = "fn f(x: u0.6, c: bit) { phase(if c { roll(x, 2) } else { x }); }"
    assert check(source).circuit.n_qubits == 7


def test_build_writes_a_module(tmp_path):
    source = "fn f(a: u3, b: u3) -> u3 { phase(bits(a) as u0.3); a + b }"
    path, out = tmp_path / "f.undo", tmp_path / "f.py"
    path.write_text(source)
    assert main(["build", str(path), "--target", "eigenkit", "-o", str(out)]) == 0
    built = runpy.run_path(str(out))["circuit"]
    assert built.build() == undoket.compile(source, "eigenkit").circuit.build()
