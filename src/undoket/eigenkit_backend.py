"""eigenkit backend: few qubits, multi-controlled X gates, mirrored uncomputation.

A simulator pays for qubits, not for controls, so sums are done in place by ladders
of `MCX` gates that need no carry register.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter
from typing import NamedTuple

from eigenkit import CircuitBuilder

from .gates import Gate, cycles, equality_terms, xor
from .ir import ONE, ZERO, Compiled, Function, Lit, Op, Value


class _Phase(NamedTuple):
    """The phase exp(2 pi i turns) where the qubit is 1."""

    turns: float
    qubit: int


class _Backend:
    def __init__(self, function: Function):
        self.function = function
        self.names = function.bits
        self.direct = function.direct()
        self.reusable = function.reusable()
        # Output bit i is qubit -1 - i, counted from the end once the size is known.
        self.qubit = {bit: -1 - i for bit, i in self.direct.items()}
        self.size = 0
        self.clean: list[int] = []
        # The controls and then the target. Every gate is its own inverse, except the
        # phases, which are never undone.
        self.gates: list[tuple[int, ...] | _Phase] = []

    def allocate(self, bit: int) -> None:
        if not self.clean:
            self.clean.append(self.size)
            self.size += 1
        self.qubit[bit] = heapq.heappop(self.clean)

    def scratch(self, bits: list[int]) -> int:
        self.names += 1
        bits.append(self.names)
        self.allocate(self.names)
        return self.names

    # ---- gates ----

    def flip(self, target: int, *controls: Lit) -> None:
        """Flip a bit when all the literals are 1."""
        if ZERO in controls:
            return
        controls = [lit for lit in controls if lit != ONE]
        negated = [(self.qubit[lit.id],) for lit in controls if lit.neg]
        gate = (*(self.qubit[lit.id] for lit in controls), self.qubit[target])
        assert len(set(gate)) == len(gate)
        self.gates += [*negated, gate, *negated]

    def run(self, gates: list[Gate]) -> None:
        for _, *args in gates:
            self.flip(args[-1], *(Lit(bit) for bit in args[:-1]))

    def add_into(
        self, target: list[int], offset: Value, carry: Lit, control: Lit = ONE
    ) -> None:
        """target += (offset if control) + carry, one controlled increment per bit."""
        # O(n^2) MCX gates. On hardware a ripple-carry adder would be better.
        rows = [(0, (carry,)), *((i, (lit, control)) for i, lit in enumerate(offset))]
        for low, lits in rows:
            for i in reversed(range(low, len(target))):
                self.flip(target[i], *lits, *map(Lit, target[low:i]))

    def take(self, value: Value, out: tuple[int, ...], free: set[int]) -> None:
        """Move a value into `out`, on the same qubits where nothing needs them any more."""
        for lit, bit in zip(value, out):
            if lit.id in free:
                self.qubit[bit] = self.qubit[lit.id]
                if lit.neg:
                    self.flip(bit)
                continue
            if bit not in self.direct:
                self.allocate(bit)
            self.run(xor(lit, bit))

    # ---- operations ----

    def compute(self, index: int, op: Op) -> None:
        scratch: list[int] = []
        getattr(self, op.kind)(index, op, scratch)
        for bit in scratch:
            heapq.heappush(self.clean, self.qubit.pop(bit))

    def add(self, index: int, op: Op, scratch: list[int]) -> None:
        a, b, (carry,), (control,) = op.args
        free = self.reusable[index]
        base, offset = min(
            ((a, b), (b, a)) if control == ONE else ((a, b),),
            key=lambda pair: (
                -sum(lit.id in free for lit in pair[0]),
                sum(lit != ZERO for lit in pair[1]),
            ),
        )
        self.take(base, op.out, free)
        self.add_into(list(op.out), offset, carry, control)

    def permute(self, index: int, op: Op, scratch: list[int]) -> None:
        (control,), after, before = op.args
        self.take(before, op.out, self.reusable[index])
        for cycle in cycles(after, before):
            for i, j in zip(cycle, cycle[1:]):
                x, y = op.out[i], op.out[j]
                self.flip(x, Lit(y))
                self.flip(y, control, Lit(x))
                self.flip(x, Lit(y))

    def mux(self, index: int, op: Op, scratch: list[int]) -> None:
        (control,), (a,), (b,) = op.args
        self.flip(op.out[0], control, a)
        self.flip(op.out[0], ~control, b)

    def phase(self, index: int, op: Op, scratch: list[int]) -> None:
        (value,) = op.args
        for i, lit in enumerate(value):
            if lit == ZERO:
                continue
            if lit == ONE:
                lit = Lit(self.scratch(scratch), True)
            flip = [(self.qubit[lit.id],)] * lit.neg
            self.gates += [
                *flip,
                _Phase(2.0 ** (i - len(value)), self.qubit[lit.id]),
                *flip,
            ]

    def carry(self, index: int, op: Op, scratch: list[int]) -> None:
        """Add into one operand with the result as an extra top bit, then restore it."""
        uses = Counter(lit.id for arg in op.args for lit in arg)

        def in_place(lit: Lit) -> bool:
            return lit.id != -1 and uses[lit.id] == 1

        a, b, (carry,) = op.args
        base, offset = min(
            ((a, b), (b, a)),
            key=lambda pair: (
                -sum(map(in_place, pair[0])),
                sum(lit != ZERO for lit in pair[1]),
            ),
        )
        (result,) = op.out
        start, target = len(self.gates), []
        for lit in base:
            if in_place(lit):
                target.append(lit.id)
                if lit.neg:
                    self.flip(lit.id)
            else:
                target.append(self.scratch(scratch))
                self.run(xor(lit, target[-1]))
        self.add_into([*target, result], offset, carry)
        self.undo(start, result)

    def eq(self, index: int, op: Op, scratch: list[int]) -> None:
        (result,) = op.out
        start = len(self.gates)
        gates, terms = equality_terms(*op.args, lambda: self.scratch(scratch))
        self.run(gates)
        self.flip(result, *terms)
        self.undo(start, result)

    def undo(self, start: int, result: int) -> None:
        """Reverse the gates from `start` on, except those that write the result."""
        kept = [gate for gate in self.gates[start:] if gate[-1] != self.qubit[result]]
        self.gates += reversed(kept)

    def compile(self) -> Compiled:
        function, inputs = self.function, []
        for name, bits in function.params:
            register = tuple(reversed(range(self.size, self.size + len(bits))))
            self.size += len(bits)
            self.qubit.update(zip(bits, register))
            inputs.append((name, register))

        spans = []
        for index, op in enumerate(function.ops):
            start = len(self.gates)
            temporary = op.out and op.out[0] not in self.direct
            if temporary and op.kind in ("carry", "eq", "mux"):
                self.allocate(op.out[0])
            self.compute(index, op)
            if temporary:
                spans.append((start, len(self.gates)))
        for i, lit in enumerate(function.result):
            if lit.id not in self.direct:
                self.names += 1
                self.qubit[self.names] = -1 - i
                self.run(xor(lit, self.names))
            elif lit.neg:
                self.flip(lit.id)
        for start, end in reversed(spans):
            self.gates += reversed(self.gates[start:end])

        size = max(1, self.size + len(function.result))  # eigenkit has no empty circuit
        circuit = CircuitBuilder(size)
        emit = {1: circuit.x, 2: circuit.cnot}
        for gate in _cancel(self.gates):
            if isinstance(gate, _Phase):
                circuit.phase_shift(2 * math.pi * gate.turns, gate.qubit % size)
            else:
                emit.get(len(gate), circuit.mcx)(*(q % size for q in gate))
        output = tuple(size - 1 - i for i in range(len(function.result)))
        return Compiled(circuit, tuple(inputs), output, {})


def _cancel(gates: list) -> list:
    """Remove pairs of equal neighbours, which undo each other."""
    kept: list = []
    for gate in gates:
        if kept and kept[-1] == gate and not isinstance(gate, _Phase):
            kept.pop()
        else:
            kept.append(gate)
    return kept


def compile_eigenkit(function: Function) -> Compiled:
    """Compile a lowered function to an `eigenkit.CircuitBuilder`."""
    return _Backend(function).compile()
