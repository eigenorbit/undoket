"""An independent interpreter of the AST and a generator of random programs."""

import math
import operator
import random
from fractions import Fraction

from undoket.syntax import (
    BIT,
    Binary,
    Call,
    Cast,
    If,
    Index,
    Name,
    Not,
    Number,
    Phase,
    Program,
    Type,
)


ARITHMETIC = {"+": operator.add, "-": operator.sub, "*": operator.mul}
LOGIC = {
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def run(
    program: Program, name: str, args: list[int], constants: dict | None = None
) -> tuple[int | None, Fraction]:
    """The result of a function as a register value, and its phase in turns."""
    function = program.functions[name]
    pending = (
        program.constants if constants is None else ()
    )  # evaluated once, by the first call
    env: dict[str, tuple[Type, int]] = {} if constants is None else constants
    constants = env
    phase = Fraction(0)

    def type_of(e) -> Type | None:
        match e:
            case Number() | Call(name="mul" | "square" | "bits"):
                return None
            case Name():
                return env[e.name][0]
            case Cast():
                return e.type
            case Call(name="roll"):
                return type_of(e.args[0])
            case Call():
                return program.functions[e.name].returns
            case If():
                return type_of(e.yes) or type_of(e.no)
            case Binary(op="<<" | ">>"):
                return type_of(e.left)
            case Binary() if e.op in ARITHMETIC:
                return type_of(e.left) or type_of(e.right)
        return BIT

    def cut(value: Fraction, type_: Type) -> int:
        return math.floor(value * 2**type_.fraction) % 2**type_.width

    def real(e) -> tuple[Type, Fraction]:
        type_ = type_of(e)
        return type_, Fraction(value(e, type_), 2**type_.fraction)

    def value(e, want: Type | None) -> int:
        nonlocal phase
        match e:
            case Number():
                return round(e.value * 2**want.fraction)
            case Name():
                return env[e.name][1]
            case Not():
                return 1 - value(e.operand, BIT)
            case Cast():
                if type_of(e.operand) is None:
                    return value(e.operand, e.type)
                return cut(real(e.operand)[1], e.type)
            case Index():
                return value(e.operand, type_of(e.operand)) >> e.index & 1
            case If():
                want = type_of(e) or want
                yes, no = value(e.yes, want), value(e.no, want)
                return yes if value(e.condition, BIT) else no
            case Call(name="bits"):
                return value(e.args[0], type_of(e.args[0]))
            case Call(name="roll"):
                want, k = type_of(e.args[0]) or want, e.args[1].value
                x, n = value(e.args[0], want), want.width
                return sum(
                    (x >> i & 1) << (i + k if i + k < n else i % k) for i in range(n)
                )
            case Call(name="mul"):
                (left, a), (_, b) = real(e.args[0]), real(e.args[1])
                whole = int(a * 2**left.fraction)
                rows = [
                    math.floor(b * Fraction(2) ** (i - left.fraction + want.fraction))
                    for i in range(left.width)
                    if whole >> i & 1
                ]
                return sum(rows) % 2**want.width
            case Call(name="square"):
                left, a = real(e.args[0])
                ones = [
                    i for i in range(left.width) if int(a * 2**left.fraction) >> i & 1
                ]
                terms = [2 * i for i in ones] + [
                    i + j + 1 for i in ones for j in ones if j < i
                ]
                shift = want.fraction - 2 * left.fraction
                return (
                    sum(2 ** (t + shift) for t in terms if t + shift >= 0) % 2**want.width
                )
            case Call():
                params = program.functions[e.name].params
                values = [value(a, p.type) for a, p in zip(e.args, params)]
                result, extra = run(program, e.name, values, constants)
                phase += extra
                return result
            case Binary(op="<<"):
                want = type_of(e) or want
                return (value(e.left, want) << e.right.value) % 2**want.width
            case Binary(op=">>"):
                return value(e.left, type_of(e) or want) >> e.right.value
            case Binary() if e.op in ARITHMETIC:
                want = type_of(e) or want
                a, b = value(e.left, want), value(e.right, want)
                return ARITHMETIC[e.op](a, b) % 2**want.width
            case Binary():
                inner = BIT if e.op in "&|^" else type_of(e.left) or type_of(e.right)
                return int(LOGIC[e.op](value(e.left, inner), value(e.right, inner)))

    for constant in pending:
        env[constant.name] = constant.type, value(constant.value, constant.type)
    env = dict(constants)
    for param, argument in zip(function.params, args):
        env[param.name] = param.type, argument
    for statement in function.body:
        if isinstance(statement, Phase):
            turns = real(statement.value)[1]  # a call in it adds its own phase first
            phase += turns
        else:
            type_ = statement.type or type_of(statement.value)
            env[statement.name] = type_, value(statement.value, type_)
    result = value(function.result, function.returns) if function.returns else None
    return result, phase % 1


def evaluate(program: Program, name: str, args: list[int]) -> int | None:
    return run(program, name, args)[0]


def random_program(seed: int) -> str:
    """A well-typed program with at most 8 input bits."""
    rng = random.Random(seed)
    names: list[tuple[str, Type]] = []

    def number(limit: int) -> Type:
        width = rng.randint(1, limit)
        return Type(width, rng.randint(1, width) if rng.random() < 0.3 else 0)

    left = 8
    for name in "abc"[: rng.randint(1, 3)]:
        if left:
            type_ = BIT if rng.random() < 0.25 else number(min(left, 5))
            left -= type_.width
            names.append((name, type_))
    params = ", ".join(f"{name}: {type_}" for name, type_ in names)

    def literal(type_: Type) -> str:
        value = Fraction(rng.randrange(2**type_.width), 2**type_.fraction)
        return str(value) if value.denominator == 1 else f"{float(value):.10f}"

    def expr(type_: Type, depth: int) -> str:
        same = [name for name, t in names if t == type_]
        if depth == 0 or rng.random() < 0.15:
            if same and rng.random() < 0.8:
                return rng.choice(same)
            source, found = rng.choice(names)
            if type_.is_bit:
                if found.is_bit:
                    return source
                if rng.random() < 0.5:
                    return f"{source}[{rng.randrange(found.width)}]"
                return f"({source} == {literal(found)})"
            if rng.random() < 0.5:
                return f"({source} as {type_})"
            return f"({literal(type_)} as {type_})"
        if rng.random() < 0.2:
            yes, no = expr(type_, depth - 1), expr(type_, depth - 1)
            if not type_.is_bit and rng.random() < 0.5:
                k = rng.randint(1, type_.width)
                yes = rng.choice([f"roll({no}, {k})", f"({no} << {k})", f"({no} >> {k})"])
            return f"(if {expr(BIT, depth - 1)} {{ {yes} }} else {{ {no} }})"
        if type_.is_bit:
            op = rng.choice(
                ["&", "|", "^", "not", "==", "!=", "<", "<=", ">", ">=", "[]"]
            )
            if op == "not":
                return f"(not {expr(BIT, depth - 1)})"
            if op in "&|^":
                return f"({expr(BIT, depth - 1)} {op} {expr(BIT, depth - 1)})"
            inner = number(5)
            if op == "[]":
                return f"{expr(inner, depth - 1)}[{rng.randrange(inner.width)}]"
            return f"({expr(inner, depth - 1)} {op} {expr(inner, depth - 1)})"
        op = rng.choice(
            ["+", "-", "*", "as", "mul", "square", "bits", "<<", ">>", "roll"]
        )
        if op == "as":
            inner = BIT if rng.random() < 0.3 else number(6)
            return f"({expr(inner, depth - 1)} as {type_})"
        if op == "*" and not type_.fraction:
            a = literal(type_) if rng.random() < 0.4 else expr(type_, depth - 1)
            return f"({a} * {expr(type_, depth - 1)})"
        if op == "mul":
            a, b = expr(number(4), depth - 1), expr(number(4), depth - 1)
            return f"(mul({a}, {b}) as {type_})"
        if op == "square":
            return f"(square({expr(number(5), depth - 1)}) as {type_})"
        if op == "bits":
            inner = Type(type_.width, rng.randint(0, type_.width))
            return f"(bits({expr(inner, depth - 1)}) as {type_})"
        if op in ("<<", ">>"):
            return f"({expr(type_, depth - 1)} {op} {rng.randint(0, type_.width)})"
        if op == "roll":
            return f"roll({expr(type_, depth - 1)}, {rng.randint(1, type_.width)})"
        return f"({expr(type_, depth - 1)} {rng.choice('+-')} {expr(type_, depth - 1)})"

    def phase() -> str:
        width = rng.randint(1, 5)
        return f"    phase({expr(Type(width, rng.randint(1, width)), 2)});\n"

    body = ""
    for name in ("p", "q", "r")[: rng.randint(0, 3)]:
        type_ = BIT if rng.random() < 0.3 else number(5)
        body += f"    let {name}: {type_} = {expr(type_, 2)};\n"
        names.append((name, type_))
        if rng.random() < 0.15:
            body += phase()
    if rng.random() < 0.2:
        return f"fn f({params}) {{\n{body}{phase()}}}\n"
    returns = BIT if rng.random() < 0.4 else number(6)
    return f"fn f({params}) -> {returns} {{\n{body}    {expr(returns, 2)}\n}}\n"
