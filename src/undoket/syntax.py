"""Lexer, recursive-descent parser and AST of undoket."""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction


class UndoketError(Exception):
    """An error in a undoket program, with the source line it comes from."""

    def __init__(self, message: str, line: int):
        super().__init__(f"line {line}: {message}")
        self.line = line


@dataclass(frozen=True)
class Type:
    """`bit`, or an unsigned number with `fraction` of its `width` bits below 1."""

    width: int
    fraction: int = 0
    is_bit: bool = False

    def __str__(self) -> str:
        if self.is_bit:
            return "bit"
        return f"u{self.width - self.fraction}" + (
            f".{self.fraction}" if self.fraction else ""
        )


BIT = Type(1, is_bit=True)


@dataclass(frozen=True)
class Number:
    value: int | Fraction
    line: int


@dataclass(frozen=True)
class Name:
    name: str
    line: int


@dataclass(frozen=True)
class Not:
    operand: Expr
    line: int


@dataclass(frozen=True)
class Cast:
    operand: Expr
    type: Type
    line: int


@dataclass(frozen=True)
class Call:
    name: str
    args: tuple[Expr, ...]
    line: int


@dataclass(frozen=True)
class Binary:
    op: str
    left: Expr
    right: Expr
    line: int


@dataclass(frozen=True)
class Index:
    operand: Expr
    index: int
    line: int


@dataclass(frozen=True)
class If:
    condition: Expr
    yes: Expr
    no: Expr
    line: int


Expr = Number | Name | Not | Cast | Call | Binary | Index | If


@dataclass(frozen=True)
class Phase:
    """The statement `phase(value);`."""

    value: Expr
    line: int


@dataclass(frozen=True)
class Binding:
    """A parameter, a `let` or a constant. Parameters have no value."""

    name: str
    type: Type | None
    value: Expr | None
    line: int


@dataclass(frozen=True)
class FunctionDef:
    name: str
    params: tuple[Binding, ...]
    returns: Type | None
    body: tuple[Binding | Phase, ...]
    result: Expr | None
    line: int


@dataclass(frozen=True)
class Program:
    constants: tuple[Binding, ...]
    functions: dict[str, FunctionDef]


KEYWORDS = {"fn", "const", "let", "as", "not", "bit", "return", "if", "else", "phase"}
BUILTINS = {"mul", "square", "roll", "bits"}
COMPARISONS = {"==", "!=", "<", "<=", ">", ">="}
TOKEN = re.compile(
    r"(?P<newline>\n)|(?P<skip>[ \t\r]+|//[^\n]*)"
    r"|(?P<number>[0-9]\w*(?:\.[0-9]\w*)?)|(?P<name>u[0-9]+\.[0-9]+|[A-Za-z_]\w*)"
    r"|(?P<op>->|==|!=|<=|>=|<<|>>|[-+*<>=&|^(){}\[\],:;])",
    re.ASCII,
)
NUMBER = re.compile(r"0x[0-9a-fA-F_]+|0b[01_]+|[0-9][0-9_]*(\.[0-9][0-9_]*)?")


def _tokens(text: str) -> list[tuple[str, str, int]]:
    tokens, position, line = [], 0, 1
    while position < len(text):
        match = TOKEN.match(text, position)
        if match is None:
            raise UndoketError(f"unexpected character {text[position]!r}", line)
        position = match.end()
        if match.lastgroup == "newline":
            line += 1
        elif match.lastgroup != "skip":
            tokens.append((match.lastgroup, match.group(), line))
    tokens.append(("end", "end of file", line))
    return tokens


class _Parser:
    def __init__(self, text: str):
        self.tokens = _tokens(text)
        self.position = 0

    @property
    def text(self) -> str:
        return self.tokens[self.position][1]

    @property
    def line(self) -> int:
        return self.tokens[self.position][2]

    def advance(self) -> str:
        text = self.text
        self.position += 1
        return text

    def accept(self, text: str) -> bool:
        if self.text == text:
            self.position += 1
            return True
        return False

    def fail(self, expected: str):
        found = self.text if self.tokens[self.position][0] == "end" else repr(self.text)
        raise UndoketError(f"expected {expected}, found {found}", self.line)

    def expect(self, text: str) -> None:
        if not self.accept(text):
            self.fail(repr(text))

    def name(self) -> str:
        reserved = self.text in KEYWORDS | BUILTINS or "." in self.text  # u1.5 is a type
        if self.tokens[self.position][0] != "name" or reserved:
            self.fail("a name")
        return self.advance()

    def program(self) -> Program:
        constants, functions = [], {}
        while self.tokens[self.position][0] != "end":
            line = self.line
            if self.accept("const"):
                constants.append(self.binding(line, typed=True))
            elif self.accept("fn"):
                function = self.function(line)
                if function.name in functions:
                    raise UndoketError(
                        f"function {function.name!r} is already defined", line
                    )
                functions[function.name] = function
            else:
                self.fail("'fn' or 'const'")
        if not functions:
            raise UndoketError("the program has no functions", self.line)
        return Program(tuple(constants), functions)

    def binding(self, line: int, typed: bool = False) -> Binding:
        name, type_ = self.name(), None
        if typed or self.text == ":":
            self.expect(":")
            type_ = self.type()
        self.expect("=")
        value = self.expression()
        self.expect(";")
        return Binding(name, type_, value, line)

    def function(self, line: int) -> FunctionDef:
        name = self.name()
        self.expect("(")
        params = self.comma_separated(self.param)
        returns = self.type() if self.accept("->") else None
        self.expect("{")
        body = []
        while self.text in ("let", "phase"):
            statement_line = self.line
            if self.advance() == "let":
                body.append(self.binding(statement_line))
            else:
                self.expect("(")
                body.append(Phase(self.expression(), statement_line))
                self.expect(")")
                self.expect(";")
        result = self.expression() if returns else None
        self.expect("}")
        return FunctionDef(name, params, returns, tuple(body), result, line)

    def param(self) -> Binding:
        line, name = self.line, self.name()
        self.expect(":")
        return Binding(name, self.type(), None, line)

    def comma_separated(self, item) -> tuple:
        """Parse items up to the closing parenthesis, which is consumed."""
        items = []
        while not self.accept(")"):
            items.append(item())
            if self.text != ")":
                self.expect(",")
        return tuple(items)

    def type(self) -> Type:
        line, text = self.line, self.advance()
        if text == "bit":
            return BIT
        if match := re.fullmatch(r"u([0-9]{1,5})(?:\.([0-9]{1,5}))?", text):
            whole, fraction = int(match[1]), int(match[2] or 0)
            if whole + fraction:
                return Type(whole + fraction, fraction)
        raise UndoketError(f"unknown type {text!r}, expected 'bit', 'uN' or 'uI.F'", line)

    def binary(self, operators: tuple[str, ...], operand) -> Expr:
        left = operand()
        while self.text in operators:
            line, op = self.line, self.advance()
            left = Binary(op, left, operand(), line)
        return left

    def expression(self) -> Expr:
        return self.binary(("|",), self.xor)

    def xor(self) -> Expr:
        return self.binary(("^",), self.conjunction)

    def conjunction(self) -> Expr:
        return self.binary(("&",), self.negation)

    def negation(self) -> Expr:
        line = self.line
        if self.accept("not"):
            return Not(self.negation(), line)
        return self.comparison()

    def comparison(self) -> Expr:
        left = self.shift()
        if self.text not in COMPARISONS:
            return left
        line, op = self.line, self.advance()
        right = self.shift()
        if self.text in COMPARISONS:
            raise UndoketError("comparisons do not chain, use '&'", self.line)
        return Binary(op, left, right, line)

    def shift(self) -> Expr:
        value = self.sum()
        while self.text in ("<<", ">>"):
            line, op = self.line, self.advance()
            value = Binary(op, value, self.whole_number(), line)
        return value

    def sum(self) -> Expr:
        return self.binary(("+", "-"), self.product)

    def product(self) -> Expr:
        return self.binary(("*",), self.cast)

    def cast(self) -> Expr:
        value = self.index()
        while self.text == "as":
            line = self.line
            self.advance()
            value = Cast(value, self.type(), line)
        return value

    def index(self) -> Expr:
        value = self.atom()
        while self.text == "[":
            line = self.line
            self.advance()
            value = Index(value, self.whole_number().value, line)
            self.expect("]")
        return value

    def whole_number(self) -> Number:
        if self.tokens[self.position][0] != "number" or "." in self.text:
            self.fail("a whole number")
        return self.atom()

    def conditional(self, line: int) -> Expr:
        condition = self.expression()
        self.expect("{")
        yes = self.expression()
        self.expect("}")
        self.expect("else")
        else_line = self.line
        if self.accept("if"):
            return If(condition, yes, self.conditional(else_line), line)
        self.expect("{")
        no = self.expression()
        self.expect("}")
        return If(condition, yes, no, line)

    def atom(self) -> Expr:
        kind, text, line = self.tokens[self.position]
        if self.accept("if"):
            return self.conditional(line)
        if self.accept("("):
            value = self.expression()
            self.expect(")")
            return value
        if kind == "number":
            self.advance()
            digits = text.replace("_", "")
            if len(digits) > 300:  # int, float and str have limits of their own
                raise UndoketError("the number is too long", line)
            if not NUMBER.fullmatch(text) or digits in ("0x", "0b"):
                raise UndoketError(f"invalid number {text!r}", line)
            if "." in digits:
                return Number(Fraction(digits), line)
            base = {"0x": 16, "0b": 2}.get(text[:2], 10)
            return Number(int(digits, base), line)
        if kind != "name" or text in KEYWORDS:
            self.fail("an expression")
        self.advance()
        if self.accept("("):
            return Call(text, self.comma_separated(self.expression), line)
        return Name(text, line)


def parse(text: str) -> Program:
    """Parse a undoket program."""
    parser = _Parser(text)
    try:
        return parser.program()
    except RecursionError:
        raise UndoketError("the expression is nested too deeply", parser.line) from None
