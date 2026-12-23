# undoket language specification

undoket is a small language for reversible computing. You write an ordinary pure
function on fixed-width integers. The compiler turns it into a quantum circuit
that maps `|x>|0>` to `|x>|f(x)>` for every input `x`, with every temporary
qubit back in `|0>` and no phase except the ones that the program asks for.

```
const LIMIT: u6 = 41;

fn tail(loss: u6) -> bit {
    loss >= LIMIT
}
```

## The core

### Types

| Type | Values |
|---|---|
| `uN` (`N >= 1`) | unsigned integers `0 .. 2^N - 1` |
| `bit` | `0` and `1` |

`u1` and `bit` are different types.

### Programs

A program is a list of constants and functions. A function body is a list of
`let` bindings followed by one result expression. Names are immutable and cannot be
bound twice. Constants are visible in every function, so a parameter or a `let`
cannot reuse their names. Functions may be called before
they are defined. Recursion is an error, because every call is inlined.

```
program = { const | fn } ;
const   = "const" NAME ":" type "=" expr ";" ;
fn      = "fn" NAME "(" [ param { "," param } [ "," ] ] ")"
          ( "->" type "{" { let | phase } expr "}" | "{" { let | phase } "}" ) ;
param   = NAME ":" type ;
let     = "let" NAME [ ":" type ] "=" expr ";" ;
phase   = "phase" "(" expr ")" ";" ;
type    = "bit" | "u" DIGITS [ "." DIGITS ] ;

expr    = xor { "|" xor } ;
xor     = and { "^" and } ;
and     = not { "&" not } ;
not     = "not" not | cmp ;
cmp     = shift [ ( "==" | "!=" | "<" | "<=" | ">" | ">=" ) shift ] ;
shift   = sum { ( "<<" | ">>" ) NUMBER } ;
sum     = product { ( "+" | "-" ) product } ;
product = cast { "*" cast } ;
cast    = index { "as" type } ;
index   = atom { "[" NUMBER "]" } ;
atom    = NUMBER | NAME | NAME "(" [ expr { "," expr } [ "," ] ] ")" | "(" expr ")" | if ;
if      = "if" expr "{" expr "}" "else" ( "{" expr "}" | if ) ;
```

Numbers are decimal, `0x` hexadecimal or `0b` binary, with optional `_`
separators. Comments start with `//` and run to the end of the line.

Comparisons bind tighter than `not`, `&`, `^` and `|`, so `a < b & c < d` means
`(a < b) & (c < d)`. Comparisons do not chain.

### Operators

| Operators | Operands | Result |
|---|---|---|
| `+` `-` | `uN`, `uN` | `uN`, modulo `2^N` |
| `*` | `uN`, `uN` | `uN`, modulo `2^N` |
| `<` `<=` `>` `>=` | `uN`, `uN` | `bit` |
| `==` `!=` | two values of the same type | `bit` |
| `&` `\|` `^` `not` | `bit` | `bit` |
| `as uN` | `uM` or `bit` | `uN`, zero-extended or truncated |

Both operands must have the same type: there is no implicit widening. A number
takes its type from the other operand, or from the annotation, parameter or
return type it is used for. A number that does not fit its type is an error, and
so is a number whose type cannot be found.

### Compilation

1. The source is parsed into an AST.
2. Calls are inlined and the function is lowered to a typed SSA form. A value is
   a little-endian tuple of literals. A literal is an SSA bit, possibly negated,
   or a constant. `not`, casts, multiplications by powers of two and constants
   are therefore only different views of existing bits, and cost nothing. Equal
   operations are computed once, and unused ones are dropped.
3. A backend computes every operation, writes the result to the output register,
   and uncomputes the temporaries in reverse order.

**kickmix.** Registers are little-endian. An `n`-bit addition writes its carries
and then its sum into one fresh register with `n - 1` Toffoli gates, and is
uncomputed by measurement with none. A comparison is uncomputed by measuring
its bit in the X basis, and its phase is fixed only when the outcome is 1. The
output register is named `return`, which is a reserved word.

**eigenkit.** Qubit 0 is the most significant bit of the first parameter and the
output register comes last, so a `bit` result is the last qubit, where amplitude
estimation expects it. The IR has no gates conditioned on a measurement outcome,
so temporaries are uncomputed by the mirrored circuit. Additions are ladders of
`MCX` gates with no carry register, done in place on the bits of an operand that
nothing else reads any more: a simulator pays for qubits, not for controls. A phase is one
`PhaseShift` gate per bit.

### Command line

```
undoket build f.undo --target kickmix|eigenkit -o out [--fn NAME]
undoket cost f.undo [--fn NAME]
```

Without `--fn`, the last function of the file is compiled. The kickmix target writes a
`.kmx` text circuit. The eigenkit target writes a Python module that defines `circuit`,
a `CircuitBuilder`. `cost` reports, for every source line, the peak number of qubits and
the expected number of Toffoli gates of the kickmix circuit. A gate conditioned on `k`
measured bits counts as `2^-k`. An operation that several lines share is counted on the
first of them, and a line that needs no operation is not listed.

## Fixed point, products and phases

### Fixed-point types

`uI.F` is an unsigned number with `I` integer bits and `F` fraction bits. `uN` is the
same type as `uN.0`. A decimal number such as `0.3326` is rounded to the nearest value
of its type, but a type without fraction bits takes whole numbers only. `+`, `-` and
comparisons need operands of the same type, as before. `as` keeps the value: it drops
low fraction bits and high integer bits, or adds zeros.

### New expressions

| Expression | Meaning |
|---|---|
| `if c { a } else { b }` | `a` when the bit `c` is 1, else `b`; `else if` chains |
| `x[i]` | bit `i` of the register, 0 is the least significant |
| `x << k`, `x >> k` | shift of the register by a constant, same type |
| `roll(x, k)` | bit `i` moves to `i + k`, and the top `k` bits wrap to the bottom of their own lane `i mod k`; equal to `x << k` when the top `k` bits are 0 |
| `bits(x)` | the same bits read as another type of the same width |
| `a * b` | product of two integers modulo `2^N`, both may be variables |
| `mul(a, b)` | truncated product of any two types |
| `square(a)` | truncated square |

`mul`, `square` and `bits` take their type from the context, as numbers do.

A truncated product keeps `F` fraction bits. `mul(a, b)` adds one row for every bit
of `a`, and each row is cut to `F` fraction bits before it is added, so the result
can be below the exact product by less than `2^-F` per row. `square(a)` drops every
term `a_i^2` and `2 a_i a_j` below `2^-F`. Both are exact when nothing is cut. A product
that is too large for its type wraps around, as a sum does.

Shifts bind looser than `+` and `-` and tighter than comparisons.

### Phases

`phase(e);` is a statement. It multiplies the amplitude by `exp(2 pi i e)`, where `e`
is a fixed-point number, so only its fraction bits matter. A function without a
return type has no result expression and no output register:

```
fn fraction_of_a_turn(x: u0.3) {
    phase(x);
}
```

Both branches of an `if` are always computed, and so are both sides of `&` and `|`. A
phase inside a called function is therefore applied whatever the condition is. kickmix
keeps 128 fraction bits of a phase.

### Reuse of qubits

A sum, or a conditional shift, can be done in place when nothing reads one of its
operands any more, also when that operand is a parameter: the uncomputation restores
it. A conditional shift in place needs a branch that only permutes the bits of the
other, which is what `roll` is for. In place saves a register, but an addition then
costs its Toffoli gates again when it is uncomputed. The kickmix backend builds both
variants and keeps the one with the smaller product of qubits and Toffoli gates.
