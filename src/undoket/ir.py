"""Type checking and lowering of the AST to a bit-level SSA form.

A value is a little-endian tuple of literals. A literal is an SSA bit, possibly
negated, or a constant, so `not`, casts, shifts and constants need no operation.
The rest is made of these operations:

    add(a, b, (c,), (k,))  a + (b if k) + c, one new bit per position
    carry(a, b, (c,))      the carry out of a + b + c, one new bit
    eq(a, b)               whether all pairs of literals are equal, one new bit
    mux((k,), (a,), (b,))  a if k else b, one new bit
    permute((k,), a, b)    a if k else b, where a is a permutation of b
    phase(a)               the phase exp(2 pi i a / 2^len(a)), no new bit
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

from .syntax import (
    BIT,
    BUILTINS,
    COMPARISONS,
    Binary,
    Binding,
    Call,
    Cast,
    Expr,
    FunctionDef,
    If,
    Index,
    Name,
    Not,
    Number,
    Phase,
    Program,
    Type,
    UndoketError,
)


class Lit(NamedTuple):
    id: int
    neg: bool = False

    def __invert__(self) -> Lit:
        return Lit(self.id, not self.neg)


ZERO = Lit(-1)
ONE = ~ZERO
Value = tuple[Lit, ...]
Env = dict[str, tuple[Type, Value]]


@dataclass(frozen=True)
class Op:
    kind: str
    args: tuple[Value, ...]
    out: tuple[int, ...]
    line: int


@dataclass(frozen=True)
class Function:
    name: str
    params: tuple[tuple[str, tuple[int, ...]], ...]
    ops: tuple[Op, ...]
    result: Value
    bits: int
    line: int

    def direct(self) -> dict[int, int]:
        """The bits that an operation can write straight into the output register.

        This needs an operation whose bits are all in the result, once each, and are
        read by nothing else: it is then never uncomputed. Maps bits to positions.
        """
        read = {lit.id for op in self.ops for arg in op.args for lit in arg}
        position = {lit.id: i for i, lit in enumerate(self.result)}
        ids = [lit.id for lit in self.result]
        return {
            bit: position[bit]
            for op in self.ops
            if all(ids.count(bit) == 1 and bit not in read for bit in op.out)
            for bit in op.out
        }

    def reusable(self) -> list[set[int]]:
        """For every operation, the bits that it may overwrite.

        Nothing else reads them until they are restored by the uncomputation, which
        is why the bits of the parameters count too.
        """
        direct, last = self.direct(), {}
        for index, op in enumerate(self.ops):
            last.update((lit.id, index) for arg in op.args for lit in arg)
        kept = {-1, *(lit.id for lit in self.result)}
        free = []
        for index, op in enumerate(self.ops):
            # A permutation names every bit twice, but it is one register.
            args = (op.args[0], op.args[2]) if op.kind == "permute" else op.args
            uses = Counter(lit.id for arg in args for lit in arg)
            temporary = op.out and op.out[0] not in direct
            free.append(
                {
                    b
                    for b, n in uses.items()
                    if n == 1 and last[b] == index and b not in kept
                }
                if temporary
                else set()
            )
        return free


@dataclass(frozen=True)
class LineCost:
    """The peak number of qubits and the expected number of Toffoli gates of a line."""

    qubits: int
    toffoli: float


@dataclass(frozen=True)
class Compiled:
    """A circuit with the qubits of its registers, least significant first."""

    circuit: object
    inputs: tuple[tuple[str, tuple], ...]
    output: tuple
    cost: dict[int, LineCost]


def majority(a: Lit, b: Lit, c: Lit) -> Lit | None:
    """The carry of a + b + c when it needs no gate, else None."""
    for x, y, z in ((a, b, c), (a, c, b), (b, c, a)):
        if x == y:
            return x
        if x == ~y:
            return z
    return None


def _parity(a: Lit, b: Lit, c: Lit) -> Lit | None:
    """The sum bit of a + b + c when it needs no gate, else None."""
    for x, y, z in ((a, b, c), (a, c, b), (b, c, a)):
        if x.id == y.id:
            return Lit(z.id, z.neg ^ x.neg ^ y.neg)
    return None


class _Lowering:
    def __init__(self, program: Program):
        self.program = program
        self.ops: list[Op] = []
        self.known: dict[tuple, Value] = {}
        self.products: dict[tuple[Lit, Lit], Lit] = {}
        self.bits = 0
        self.stack: list[str] = []

    # ---- operations ----

    def fresh(self, count: int) -> tuple[int, ...]:
        self.bits += count
        return tuple(range(self.bits - count, self.bits))

    def op(self, kind: str, *args: Value, width: int, line: int) -> Value:
        key = (kind, *args)
        if kind in ("carry", "eq") or (kind == "add" and args[3] == (ONE,)):
            key = (kind, *sorted(args[:2]), *args[2:])
        if key not in self.known:
            out = self.fresh(width)
            self.ops.append(Op(kind, args, out, line))
            self.known[key] = tuple(map(Lit, out))
        return self.known[key]

    def add(
        self, a: Value, b: Value, line: int, control: Lit = ONE, carry: Lit = ZERO
    ) -> Value:
        """a + (b if control) + carry"""
        if control != ONE:
            b = tuple({control: ONE, ~control: ZERO}.get(y, y) for y in b)
        # A bit of a controlled operand is known only when it is 0. The others get
        # names of their own, so that no rule below applies to them.
        seen = tuple(
            y if control == ONE or y == ZERO else Lit(-2 - i) for i, y in enumerate(b)
        )
        total: Value = ()
        start = 0
        while start < len(a):
            x, y = a[start], seen[start]
            bit, following = _parity(x, y, carry), majority(x, y, carry)
            if any(lit is not None and lit.id < -1 for lit in (bit, following)):
                bit = None  # it is a controlled bit, which needs a gate
            if bit is not None and (following is not None or start == len(a) - 1):
                total += (bit,)
                carry, start = following, start + 1
                continue
            # The sum needs gates up to the next position whose carry is known again.
            end = (
                next((i for i in range(start, len(a)) if a[i] == seen[i]), len(a) - 1) + 1
            )
            last = end
            while (
                end == len(a)
                and last - start > 1
                and all(a[i] == ~seen[i] for i in (last - 1, last - 2))
            ):
                last -= 1  # the sign bit of a difference repeats
            args = (a[start:last], b[start:last], (carry,), (control,))
            total += self.op("add", *args, width=last - start, line=line)
            total += (total[-1],) * (end - last)
            carry, start = a[end - 1], end
        return total

    def both(self, a: Lit, b: Lit, line: int) -> Lit:
        """a & b. The products of negated operands differ from it by sums only."""
        a, b = sorted((a, b))
        if (a, b) not in self.products:
            if known := self.products.get((~a, b)):
                lit = self.add((b,), (known,), line)[0]
            elif known := self.products.get((a, ~b)):
                lit = self.add((a,), (known,), line)[0]
            elif known := self.products.get((~a, ~b)):
                lit = self.add((a,), (b,), line, carry=~known)[0]
            else:
                lit = self.equal((a, b), (ONE, ONE), line)[0]
            if lit.id == -1 or a.id in (-1, b.id):
                return lit
            self.products[a, b] = lit
        return self.products[a, b]

    def accumulate(
        self, rows: list[tuple[Lit, int, Value]], width: int, line: int
    ) -> Value:
        """The sum of `row << shift` over the rows whose control is 1, cut to `width` bits.

        Rows are given from the lowest to the highest. The top of the running total is
        then still 0, and every addition is only as wide as its row.
        """
        total = (ZERO,) * width
        for control, shift, row in rows:
            row = (ZERO,) * shift + row[max(0, -shift) :]
            row = (row + (ZERO,) * width)[:width]
            if control == ZERO:
                continue
            if total == (ZERO,) * width:
                total = tuple(self.both(control, lit, line) for lit in row)
            else:
                total = self.add(total, row, line, control)
        return total

    def product(self, a: Value, b: Value, shift: int, width: int, line: int) -> Value:
        """The sum of a[i] * (b << (i + shift)), every row cut below bit 0."""
        return self.accumulate(
            [(lit, i + shift, b) for i, lit in enumerate(a)], width, line
        )

    def square(self, a: Value, shift: int, width: int, line: int) -> Value:
        """a^2 << shift, one row a[i] * (2^2i + the terms 2 a[i] a[j] with j < i)."""
        rows = [(a[0], shift, (ONE,))]
        for i in range(1, len(a)):
            if 2 * i + shift < 0:
                continue  # every term is cut, and so is the carry of the last two
            # At position 2i, 1 + a[i-1] is ~a[i-1] with the carry a[i-1].
            row = (*a[: i - 1], ~a[i - 1], a[i - 1])
            rows.append((a[i], i + 1 + shift, row))
        return self.accumulate(rows, width, line)

    def choose(self, control: Lit, a: Value, b: Value, line: int) -> Value:
        """a if control else b"""
        if control.id == -1:
            return a if control == ONE else b
        a = tuple({control: ONE, ~control: ZERO}.get(x, x) for x in a)
        b = tuple({control: ZERO, ~control: ONE}.get(y, y) for y in b)
        moved = [i for i in range(len(a)) if a[i] != b[i]]
        before, after = tuple(b[i] for i in moved), tuple(a[i] for i in moved)
        # Only 0 may repeat, it is then a new qubit in every place. A bit and its negation
        # are one qubit too.
        distinct = all(
            n == 1 for n in Counter(lit.id for lit in before if lit != ZERO).values()
        )
        if moved and ONE not in before and distinct and Counter(before) == Counter(after):
            new = self.op(
                "permute", (control,), after, before, width=len(moved), line=line
            )
            result = list(b)
            for i, lit in zip(moved, new):
                result[i] = lit
            return tuple(result)
        return tuple(self.choose_bit(control, x, y, line) for x, y in zip(a, b))

    def choose_bit(self, control: Lit, a: Lit, b: Lit, line: int) -> Lit:
        if a == b:
            return a
        if a == ~b:
            return self.add((control,), (b,), line)[0]
        if b == ZERO:
            return self.both(control, a, line)
        if b == ONE:
            return ~self.both(control, ~a, line)
        if a.id == -1:
            return self.choose_bit(~control, b, a, line)
        return self.op("mux", (control,), (a,), (b,), width=1, line=line)[0]

    def less(self, a: Value, b: Value, line: int) -> Value:
        """a < b is the carry out of ~a + b."""
        a, carry = invert(a), ZERO
        while a and a[-1] == ~b[-1]:  # equal top bits pass the carry on
            a, b = a[:-1], b[:-1]
        for i, (x, y) in reversed(list(enumerate(zip(a, b)))):
            if x == y:  # the carry is known here, whatever is below
                a, b, carry = a[i + 1 :], b[i + 1 :], x
                break
        for i, (x, y) in enumerate(zip(a, b)):
            following = majority(x, y, carry)
            if following is None:
                return self.op("carry", a[i:], b[i:], (carry,), width=1, line=line)
            carry = following
        return (carry,)

    def equal(self, a: Value, b: Value, line: int) -> Value:
        pairs = {}
        for x, y in zip(a, b):
            if x.id == y.id:
                if x != y:
                    return (ZERO,)
                continue
            if x.id == -1:
                x, y = y, x
            if y.id == -1:  # the pair only says what x must be
                x, y = (x if y == ONE else ~x), ONE
            if (~x, y) in pairs:
                return (ZERO,)
            pairs[x, y] = None
        if not pairs:
            return (ONE,)
        a, b = zip(*pairs)
        if len(a) == 1:
            return a if b == (ONE,) else invert(self.add(a, b, line))
        return self.op("eq", a, b, width=1, line=line)

    # ---- types ----

    def infer(self, e: Expr, env: Env) -> Type | None:
        """The type of an expression, or None if it is made of numbers only."""
        match e:
            case Number():
                return None
            case Name():
                return self.lookup(e, env)[0]
            case Not():
                return BIT
            case Cast():
                return e.type
            case Index():
                return BIT
            case If():
                return self.infer(e.yes, env) or self.infer(e.no, env)
            case Call() if e.name in BUILTINS:
                return self.infer(e.args[0], env) if e.name == "roll" and e.args else None
            case Call():
                returns = self.callee(e).returns
                if returns is None:
                    raise UndoketError(f"{e.name!r} returns nothing", e.line)
                return returns
            case Binary() if e.op in ("<<", ">>"):
                return self.infer(e.left, env)
            case Binary():
                if e.op in ("+", "-", "*"):
                    return self.infer(e.left, env) or self.infer(e.right, env)
                return BIT

    def lookup(self, e: Name, env: Env) -> tuple[Type, Value]:
        if e.name not in env:
            raise UndoketError(f"unknown name {e.name!r}", e.line)
        return env[e.name]

    def callee(self, e: Call) -> FunctionDef:
        if e.name not in self.program.functions:
            raise UndoketError(f"unknown function {e.name!r}", e.line)
        return self.program.functions[e.name]

    # ---- expressions ----

    def value(self, e: Expr, env: Env, want: Type | None = None) -> tuple[Type, Value]:
        """Lower an expression and check that it has the wanted type."""
        found, value = self.expression(e, env, want)
        if want is not None and found != want:
            raise UndoketError(f"expected {want}, found {found}", e.line)
        return found, value

    def expression(self, e: Expr, env: Env, want: Type | None) -> tuple[Type, Value]:
        match e:
            case Number():
                return self.number(e, want)
            case Name():
                return self.lookup(e, env)
            case Not():
                return BIT, invert(self.value(e.operand, env, BIT)[1])
            case Cast():
                return e.type, self.cast(e, env)
            case Call() if e.name in BUILTINS:
                return self.builtin(e, env, want)
            case Call():
                return self.call(e, env)
            case Index():
                found, value = self.value(e.operand, env)
                if e.index >= len(value):
                    raise UndoketError(f"{found} has no bit {e.index}", e.line)
                return BIT, (value[e.index],)
            case If():
                return self.conditional(e, env, want)
            case Binary() if e.op in ("<<", ">>"):
                found, value = self.expression(e.left, env, want)
                count, zeros = min(e.right.value, len(value)), (ZERO,) * len(value)
                shifted = zeros[:count] + value if e.op == "<<" else value[count:] + zeros
                return found, shifted[: len(value)]
            case Binary():
                return self.binary(e, env, want)

    def number(self, e: Number, want: Type | None) -> tuple[Type, Value]:
        shown = e.value if isinstance(e.value, int) else f"{float(e.value):g}"
        if want is None:
            raise UndoketError(
                f"cannot find the type of {shown}, add an annotation", e.line
            )
        value = round(e.value * 2**want.fraction)
        whole = want.fraction > 0 or isinstance(e.value, int) or e.value.denominator == 1
        if value >> want.width or not whole:
            raise UndoketError(f"{shown} does not fit in {want}", e.line)
        return want, tuple(Lit(-1, bool(value >> i & 1)) for i in range(want.width))

    def conditional(self, e: If, env: Env, want: Type | None) -> tuple[Type, Value]:
        (control,) = self.value(e.condition, env, BIT)[1]
        want = self.infer(e.yes, env) or self.infer(e.no, env) or want
        found, yes = self.value(e.yes, env, want)
        no = self.value(e.no, env, found)[1]
        return found, self.choose(control, yes, no, e.line)

    def cast(self, e: Cast, env: Env) -> Value:
        if e.type.is_bit:
            raise UndoketError("cannot cast to bit, compare with 0 instead", e.line)
        if self.infer(e.operand, env) is None:
            return self.value(e.operand, env, e.type)[1]
        found, value = self.value(e.operand, env)
        more = e.type.fraction - found.fraction
        value = (ZERO,) * more + value[max(0, -more) :]
        return (value + (ZERO,) * e.type.width)[: e.type.width]

    def builtin(self, e: Call, env: Env, want: Type | None) -> tuple[Type, Value]:
        self.check_count(e, 2 if e.name in ("mul", "roll") else 1)
        if e.name == "roll":
            found, value = self.expression(e.args[0], env, want)
            count = e.args[1].value if isinstance(e.args[1], Number) else 0
            if not (isinstance(count, int) and 0 < count <= len(value)):
                raise UndoketError(f"cannot roll {found} by {_shown(e.args[1])}", e.line)
            top = value[len(value) - count :]
            wrapped = {(len(value) - count + i) % count: lit for i, lit in enumerate(top)}
            return found, tuple(wrapped[i] for i in range(count)) + value[:-count]
        if want is None:
            raise UndoketError(
                f"cannot find the type of {e.name}, add an annotation", e.line
            )
        if want.is_bit and e.name != "bits":
            raise UndoketError(f"{e.name!r} gives a number, not a bit", e.line)
        found, a = self.value(e.args[0], env)
        if e.name == "bits":
            if len(a) != want.width:
                raise UndoketError(
                    f"{found} has {len(a)} bits, {want} has {want.width}", e.line
                )
            return want, a
        if e.name == "square":
            shift = want.fraction - 2 * found.fraction
            return want, self.square(a, shift, want.width, e.line)
        other, b = self.value(e.args[1], env)
        shift = want.fraction - found.fraction - other.fraction
        return want, self.product(a, b, shift, want.width, e.line)

    def check_count(self, e: Call, count: int) -> None:
        if len(e.args) != count:
            plural = "" if count == 1 else "s"
            raise UndoketError(
                f"{e.name!r} takes {count} argument{plural}, got {len(e.args)}", e.line
            )

    def call(self, e: Call, env: Env) -> tuple[Type, Value]:
        function = self.callee(e)
        self.check_count(e, len(function.params))
        if function.returns is None:
            raise UndoketError(f"{e.name!r} returns nothing", e.line)
        if e.name in self.stack:
            raise UndoketError(f"{e.name!r} calls itself, and calls are inlined", e.line)
        args = [self.value(a, env, p.type)[1] for a, p in zip(e.args, function.params)]
        return function.returns, self.body(function, args)

    def binary(self, e: Binary, env: Env, want: Type | None) -> tuple[Type, Value]:
        if e.op in ("&", "|", "^"):
            operand = BIT
        else:
            operand = self.infer(e.left, env) or self.infer(e.right, env)
            if e.op not in COMPARISONS:
                operand = operand or want
        kind, a = self.expression(e.left, env, operand)
        if e.op in ("&", "|", "^"):
            if kind != BIT:
                raise UndoketError(f"{e.op!r} needs bit operands, found {kind}", e.line)
        elif e.op not in ("==", "!=") and kind.is_bit:
            raise UndoketError(f"{e.op!r} needs uN operands, found bit", e.line)
        elif e.op == "*" and kind.fraction:
            raise UndoketError(f"'*' needs uN operands, found {kind}, use 'mul'", e.line)
        b = self.value(e.right, env, kind)[1]
        result = self.apply(e.op, a, b, e.line)
        return (BIT if operand == BIT or e.op in COMPARISONS else kind), result

    def apply(self, op: str, a: Value, b: Value, line: int) -> Value:
        match op:
            case "+":
                return self.add(a, b, line)
            case "-":  # a - b is ~(~a + b)
                return invert(self.add(invert(a), b, line))
            case "*":
                if all(lit.id == -1 for lit in b):
                    a, b = b, a  # a constant on the left has rows that cost nothing
                return self.product(a, b, 0, len(a), line)
            case "<":
                return self.less(a, b, line)
            case ">":
                return self.less(b, a, line)
            case ">=":
                return invert(self.less(a, b, line))
            case "<=":
                return invert(self.less(b, a, line))
            case "==":
                return self.equal(a, b, line)
            case "!=":
                return invert(self.equal(a, b, line))
            case "^":
                return self.add(a, b, line)
            case "&":
                return (self.both(*a, *b, line),)
            case "|":
                return (~self.both(~a[0], ~b[0], line),)

    # ---- functions ----

    def bind(self, env: Env, binding: Binding, type_: Type, value: Value) -> None:
        if binding.name in env:
            raise UndoketError(f"{binding.name!r} is already defined", binding.line)
        env[binding.name] = type_, value

    def body(self, function: FunctionDef, args: list[Value]) -> Value:
        self.stack.append(function.name)
        env = dict(self.constants)
        for param, value in zip(function.params, args):
            self.bind(env, param, param.type, value)
        for statement in function.body:
            if isinstance(statement, Phase):
                self.phase(statement, env)
            else:
                self.bind(
                    env, statement, *self.value(statement.value, env, statement.type)
                )
        result: Value = ()
        if function.returns:
            result = self.value(function.result, env, function.returns)[1]
        self.stack.pop()
        return result

    def phase(self, statement: Phase, env: Env) -> None:
        found, value = self.value(statement.value, env)
        if not found.fraction:
            raise UndoketError(
                f"a phase needs fraction bits, found {found}", statement.line
            )
        value = (value + (ZERO,) * found.fraction)[
            : found.fraction
        ]  # whole turns do nothing
        self.ops.append(Op("phase", (value,), (), statement.line))

    def run(self, function: FunctionDef) -> Function:
        self.constants: Env = {}
        for constant in self.program.constants:
            value = self.value(constant.value, self.constants, constant.type)
            self.bind(self.constants, constant, *value)
        params = tuple((p.name, self.fresh(p.type.width)) for p in function.params)
        result = self.body(function, [tuple(map(Lit, bits)) for _, bits in params])
        ops = _live(self.ops, result)
        return Function(function.name, params, ops, result, self.bits, function.line)


def _shown(e: Expr) -> str:
    return str(e.value) if isinstance(e, Number) else "a variable"


def invert(value: Value) -> Value:
    return tuple(~lit for lit in value)


def _live(ops: list[Op], result: Value) -> tuple[Op, ...]:
    """Drop the operations and the high sum bits that the result does not need."""
    used = {lit.id for lit in result}
    kept = []
    for op in reversed(ops):
        width = max((i + 1 for i, bit in enumerate(op.out) if bit in used), default=0)
        if width == 0 and op.kind != "phase":
            continue
        if width < len(op.out) and op.kind == "add":
            a, b, *rest = op.args
            op = Op(op.kind, (a[:width], b[:width], *rest), op.out[:width], op.line)
        kept.append(op)
        used.update(lit.id for arg in op.args for lit in arg)
    return tuple(reversed(kept))


def lower(program: Program, name: str | None = None) -> Function:
    """Check the whole program and lower one function, by default the last one."""
    name = name or list(program.functions)[-1]
    if name not in program.functions:
        raise UndoketError(f"no function {name!r} in the program", 1)
    line = 1
    try:
        for function in program.functions.values():
            line = function.line
            lowered = _Lowering(program).run(function)
            if function.name == name:
                chosen = lowered
    except RecursionError:
        raise UndoketError("an expression is nested too deeply", line) from None
    return chosen
