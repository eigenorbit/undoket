"""kickmix backend: little-endian registers and measurement-based uncomputation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from fractions import Fraction

import kickmix as km

from .gates import Gate, cycles, equality_terms, xor
from .ir import ONE, ZERO, Compiled, Function, LineCost, Lit, Op, Value, majority


INVERSE = {"and": "unand", "unand": "and"}


def _inverse(gates: list[Gate]) -> list[Gate]:
    return [(INVERSE.get(name, name), *args) for name, *args in reversed(gates)]


def _majority(a: Lit, b: Lit, c: Lit) -> tuple[list[Gate], Lit, Lit, Lit]:
    """Gates after which the carry of a + b + c is (u & v) ^ w."""
    free = majority(a, b, c)
    if free is not None:
        return [], ZERO, ZERO, free
    known = [lit for lit in (a, b, c) if lit.id == -1]
    if known:
        u, v = (lit for lit in (a, b, c) if lit.id != -1)
        return ([], u, v, ZERO) if known == [ZERO] else ([], ~u, ~v, ONE)
    gates = [("cx", c.id, a.id), ("cx", c.id, b.id)]
    return gates, Lit(a.id, a.neg ^ c.neg), Lit(b.id, b.neg ^ c.neg), c


def _select(control: Lit, a: Lit, b: Lit) -> tuple[list[Gate], Lit, Lit, Lit]:
    """Gates after which (a if control else b) is (u & v) ^ w."""
    if b == ZERO:
        return [], control, a, ZERO
    if a == ZERO:
        return [], ~control, b, ZERO
    return [("cx", b.id, a.id)], control, Lit(a.id, a.neg ^ b.neg), b


def _write(form: tuple[list[Gate], Lit, Lit, Lit], target: int) -> list[Gate]:
    """target := (u & v) ^ w, for a target in |0>. It is erased with no Toffoli gate."""
    inputs, u, v, w = form
    gates = [*inputs, ("and", u, v, target), *_inverse(inputs)] if u != ZERO else []
    return gates + xor(w, target)


class _Backend:
    def __init__(self, function: Function, reuse: bool):
        self.function = function
        self.direct = function.direct()
        self.reusable = function.reusable() if reuse else [set()] * len(function.ops)
        self.builder = km.CircuitBuilder()
        self.qubit: dict[int, km.q] = {}
        self.names = function.bits
        self.depth = 0
        self.line = function.line
        self.toffoli: dict[int, float] = defaultdict(float)
        self.peak: dict[int, int] = defaultdict(int)

    # ---- qubits ----

    def allocate(self, bits: Iterable[int]) -> None:
        for bit in bits:
            self.qubit[bit] = self.builder.alloc_qubits(1)[0]
        self.measure_peak()

    def free(self, bits: Iterable[int]) -> None:
        for bit in bits:
            self.builder.free(self.qubit.pop(bit))

    def measure_peak(self) -> None:
        self.peak[self.line] = max(
            self.peak[self.line], self.builder.num_allocated_qubits
        )

    def scratch(self, bits: list[int]) -> int:
        self.names += 1
        bits.append(self.names)
        return self.names

    # ---- gates ----

    @contextmanager
    def positive(self, *lits: Lit):
        """Flip the negated literals, so that plain controls can be used."""
        flipped = [self.qubit[lit.id] for lit in lits if lit.neg]
        for q in flipped:
            self.builder.x(q)
        yield [self.qubit[lit.id] for lit in lits]
        for q in flipped:
            self.builder.x(q)

    def run(self, gates: list[Gate]) -> None:
        for name, *args in gates:
            # kickmix accepts repeated qubits and builds a wrong circuit
            ids = {-1, *(arg.id if isinstance(arg, Lit) else arg for arg in args)}
            assert len(ids) == len(args) + 1
            controls = [arg for arg in args if isinstance(arg, Lit)]
            rest = [self.qubit[arg] for arg in args[len(controls) :]]
            with self.positive(*controls) as qubits:
                getattr(
                    self.builder, {"and": "init_and", "unand": "del_and"}.get(name, name)
                )(*qubits, *rest)
            if name in ("and", "ccx", "cswap"):
                self.toffoli[self.line] += 0.5**self.depth

    def phase_flip(self, u: Lit, v: Lit, w: Lit) -> None:
        """Negate the amplitudes where (u & v) ^ w is 1."""
        if u != ZERO:
            with self.positive(u, v) as controls:
                self.builder.cz(*controls)
        if w.id != -1:
            self.builder.z(self.qubit[w.id])
        if w.neg:
            self.builder.neg()

    # ---- operations, each returns its own uncomputation ----

    def perform(
        self, op: Op, gates: list[Gate], scratch: list[int], reused: dict[int, int]
    ) -> Callable[[], None]:
        """Run gates that fill `op.out`, some of whose bits take the qubits of others."""
        fresh = [bit for bit in op.out if bit not in reused and bit not in self.direct]
        self.qubit.update((new, self.qubit[old]) for new, old in reused.items())
        self.allocate(fresh)
        self.allocate(scratch)
        self.run(gates)
        self.free(scratch)

        def undo() -> None:
            self.allocate(scratch)
            self.run(_inverse(gates))
            self.free(scratch)
            self.free(fresh)
            for bit in reused:
                del self.qubit[bit]

        return undo

    def take(self, value: Value, out: tuple[int, ...], free: set[int]):
        """Move a value into `out`, in place where its bits are free."""
        reused = {bit: lit.id for lit, bit in zip(value, out) if lit.id in free}
        gates = []
        for lit, bit in zip(value, out):
            gates += [("x", bit)] * lit.neg if bit in reused else xor(lit, bit)
        return gates, reused

    def add(self, index: int, op: Op):
        a, b, (carry,), (control,) = op.args
        free, scratch = self.reusable[index], []

        def count(value: Value) -> int:
            return sum(lit.id in free for lit in value)

        if control == ONE and count(b) > count(a):
            a, b = b, a
        # In place saves qubits, but the uncomputation then costs as much as the sum.
        in_place = 2 * count(a) >= len(a)
        load, b = self.controlled(b, control, scratch)
        if in_place:
            gates, reused = self.take(a, op.out, free)
            gates += load + self.add_into(op.out, b, carry, scratch)
        else:
            reused = {}
            gates = load + self.sum(op.out, a, b, carry)
        return self.perform(op, gates + _inverse(load), scratch, reused)

    def controlled(self, value: Value, control: Lit, scratch: list[int]):
        """Gates that compute `value if control else 0` into scratch bits."""
        if control == ONE:
            return [], value
        gates, made = [], {ZERO: ZERO, ONE: control}
        for lit in value:
            if lit in made:
                continue
            bit = self.scratch(scratch)
            if ~lit in made:
                gates += xor(control, bit) + xor(made[~lit], bit)
            else:
                gates.append(("and", control, lit, bit))
            made[lit] = Lit(bit)
        return gates, tuple(made[lit] for lit in value)

    def sum(self, out: tuple[int, ...], a: Value, b: Value, carry: Lit) -> list[Gate]:
        """out := a + b + carry, for clean bits.

        Bit i holds the carry into position i until the sum bit replaces it, so there
        is no other register. Backwards, every carry is erased by a measurement.
        """
        gates = xor(carry, out[0])
        for i, bit in enumerate(out):
            if i + 1 < len(out):
                gates += _write(_majority(a[i], b[i], carry), out[i + 1])
                carry = Lit(out[i + 1])
            gates += xor(a[i], bit) + xor(b[i], bit)
        return gates

    def add_into(
        self, target: tuple[int, ...], b: Value, carry: Lit, scratch: list[int]
    ) -> list[Gate]:
        """target += b + carry. The carries go up into scratch bits and are erased going down."""
        gates, top = [], len(target) - 1
        carries, steps = [carry], [[]]
        for i in range(top):
            form = _majority(Lit(target[i]), b[i], carries[i])
            inputs, u, v, w = form
            step = []
            if i == top - 1:  # the last carry goes straight into the sum
                if u != ZERO:
                    gates += [*inputs, ("ccx", u, v, target[top]), *_inverse(inputs)]
                gates += xor(w, target[top])
                w = ZERO
            elif u != ZERO:
                w = Lit(self.scratch(scratch))
                step = _write(form, w.id)
            gates += step
            steps.append(step)
            carries.append(w)
        for i in reversed(range(top + 1)):
            gates += (
                xor(b[i], target[i]) + xor(carries[i], target[i]) + _inverse(steps[i])
            )
        return gates

    def permute(self, index: int, op: Op):
        (control,), after, before = op.args
        if all(lit == ZERO or lit.id in self.reusable[index] for lit in before):
            gates, reused = self.take(before, op.out, self.reusable[index])
            for cycle in cycles(after, before):
                for i, j in zip(cycle, cycle[1:]):
                    gates.append(("cswap", control, op.out[i], op.out[j]))
            return self.perform(op, gates, [], reused)
        gates = []
        for a, b, bit in zip(after, before, op.out):
            gates += _write(_select(control, a, b), bit)
        return self.perform(op, gates, [], {})

    def carry(self, index: int, op: Op):
        a, b, (carry,) = op.args

        def form(scratch: list[int]):
            gates, low = [], carry
            for x, y in zip(a[:-1], b[:-1]):
                step = _majority(x, y, low)
                low = step[3]
                if step[1] != ZERO:
                    low = Lit(self.scratch(scratch))
                    gates += _write(step, low.id)
            inputs, *rest = _majority(a[-1], b[-1], low)
            return gates + inputs, *rest

        return self.predicate(op, form)

    def eq(self, index: int, op: Op):
        def form(scratch: list[int]):
            gates, terms = equality_terms(*op.args, lambda: self.scratch(scratch))
            first, *middle, last = terms
            for term in middle:
                bit = self.scratch(scratch)
                gates.append(("and", first, term, bit))
                first = Lit(bit)
            return gates, first, last, ZERO

        return self.predicate(op, form)

    def mux(self, index: int, op: Op):
        (control,), (a,), (b,) = op.args
        return self.predicate(op, lambda scratch: _select(control, a, b))

    def predicate(self, op: Op, form: Callable):
        """Compute one bit (u & v) ^ w, where `form` gives the gates that prepare u, v and w.

        To erase it, measure it in the X basis. Outcome 1 leaves the phase (-1)^bit, so
        only then the predicate is computed again, straight into the phase.
        """
        (result,), scratch = op.out, []
        gates, u, v, w = form(scratch)
        if result not in self.direct:
            self.allocate([result])
        self.allocate(scratch)
        self.run(gates + ([("and", u, v, result)] if u != ZERO else []) + xor(w, result))
        self.run(_inverse(gates))
        self.free(scratch)

        def undo() -> None:
            outcome = self.builder.alloc_bits(1)[0]
            self.builder.hmr(self.qubit[result], outcome)
            self.free([result])
            self.builder.push_condition(outcome)
            self.depth += 1
            self.allocate(scratch)
            self.run(gates)
            self.phase_flip(u, v, w)
            self.run(_inverse(gates))
            self.free(scratch)
            self.depth -= 1
            self.builder.pop_condition()
            self.builder.free(outcome)

        return undo

    def phase(self, index: int, op: Op) -> None:
        (value,) = op.args
        for i, lit in enumerate(value):
            if lit == ZERO:
                continue
            constant = [self.scratch([])] if lit == ONE else []
            self.allocate(constant)
            bit = Lit(constant[0], True) if constant else lit
            with self.positive(bit) as (q,):
                self.builder.z_pow(
                    q, Fraction(2) ** (i - len(value) + 1)
                )  # in half turns
            self.free(constant)

    def compile(self) -> Compiled:
        function, builder = self.function, self.builder
        inputs = []
        for name, bits in function.params:
            register = tuple(builder.create_quantum_register(len(bits), name=name))
            self.qubit.update(zip(bits, register))
            inputs.append((name, register))
        output: tuple = ()
        if function.result:
            output = tuple(
                builder.create_quantum_register(len(function.result), name="return")
            )
        self.measure_peak()

        self.qubit.update((bit, output[i]) for bit, i in self.direct.items())
        undo = []
        for index, op in enumerate(function.ops):
            self.line = op.line
            self.measure_peak()
            step = getattr(self, op.kind)(index, op)
            if op.out and op.out[0] not in self.direct:
                undo.append((op.line, step))
        self.line = function.line
        for q, lit in zip(output, function.result):
            if lit.id != -1 and lit.id not in self.direct:
                builder.cx(self.qubit[lit.id], q)
            if lit.neg:
                builder.x(q)
        for self.line, step in reversed(undo):
            step()

        cost = {n: LineCost(self.peak[n], self.toffoli[n]) for n in sorted(self.peak)}
        return Compiled(builder.finish_circuit(), tuple(inputs), output, cost)


def compile_kickmix(function: Function, reuse: bool | None = None) -> Compiled:
    """Compile a lowered function to a `kickmix.Circuit`."""

    def price(compiled: Compiled) -> tuple[float, int]:
        qubits = compiled.circuit.num_qubits
        return qubits * max(
            1, sum(line.toffoli for line in compiled.cost.values())
        ), qubits

    variants = (False, True) if reuse is None else (reuse,)
    return min((_Backend(function, choice).compile() for choice in variants), key=price)
