# How undoket works

This page follows one program from its text to its circuits:

```rust
const LIMIT: u6 = 28;

fn loss(x1: u3, x2: u3, x3: u3) -> u6 {
    3 * (x1 as u6) + 2 * (x2 as u6) + (x3 as u6)
}

fn tail(x1: u3, x2: u3, x3: u3) -> bit {
    loss(x1, x2, x3) >= LIMIT
}
```

It is [`examples/portfolio_tail.undo`](../examples/portfolio_tail.undo). The syntax and the
types are described in the [language reference](spec.md).

```mermaid
flowchart LR
    A[source text] --> B[syntax tree]
    B --> C[operations on single bits]
    C --> D[kickmix circuit<br/>and cost by line]
    C --> E[eigenkit circuit]
```

| Step | File |
|---|---|
| text to syntax tree | [`src/undoket/syntax.py`](../src/undoket/syntax.py) |
| syntax tree to operations on bits | [`src/undoket/ir.py`](../src/undoket/ir.py) |
| operations to a kickmix circuit, with the cost | [`src/undoket/kickmix_backend.py`](../src/undoket/kickmix_backend.py) |
| operations to an eigenkit circuit | [`src/undoket/eigenkit_backend.py`](../src/undoket/eigenkit_backend.py) |

## 1. From expressions to operations on bits

A value is a list of literals, the least significant first. A literal is a bit, a negated
bit, 0 or 1. Many expressions only pick other literals, so they need no gates:

- `x1 as u6` adds three zeros;
- `2 * (x2 as u6)` moves the bits up by one place;
- `not c` negates a literal;
- `28` is the list `0 0 1 1 1 0`.

What is left for `tail` is four operations. Here `b0 b1 b2` are the bits of `x1`,
`b3 b4 b5` those of `x2`, and `b6 b7 b8` those of `x3`:

| Operation | Operands, lowest bit first | New bits |
|---|---|---|
| `add` | `b1 b2 0 0` + `b0 b1 b2 0` | `b9` to `b12` |
| `add` | `b9 b10 b11 b12 0` + `b3 b4 b5 0 0` | `b13` to `b17` |
| `add` | `b0 b13 b14 b15 b16 b17` + `b6 b7 b8 0 0 0` | `b18` to `b23` |
| `carry` | `~b21 ~b22 ~b23` + `1 1 0`, carry in `~b20` | `b24` |

The first line is `3 * x1`, which is `x1 + 2 * x1`. The lowest bit of the product is `b0`
itself, so the sum starts one place higher. The last line is the comparison: `a >= b` is
the negated carry of `~a + b`. The limit 28 ends in two zeros, so the two lowest bits of
the loss do not matter and are not read.

The same step inlines the calls, computes equal operations once and drops operations that
nobody reads.

## 2. Why temporaries must be undone

The bits `b9` to `b23` are temporary, but on a quantum computer they cannot be thrown
away. A leftover value is entangled with the input, and different inputs then no longer
interfere in the steps that follow. So every temporary returns to `|0>`, and the circuit can
be used inside any algorithm. Some algorithms would not need this: amplitude estimation
runs the oracle backwards in every step, which also removes what the oracle left behind.

The two backends clean up in different ways.

## 3. The kickmix circuit

[kickmix](https://pypi.org/project/kickmix/) circuits are made of reversible gates, phases
and measurements. They model a fault-tolerant computer, where a Toffoli gate is expensive
and a measurement is cheap.

- **A sum** of `n` bits goes into a new register and costs `n - 1` Toffoli gates. Its
  carries are erased by measuring them in the X basis. The outcome is random, and an
  outcome of 1 leaves a phase that a cheap CZ gate repairs. Undoing the sum costs no
  Toffoli gate at all.
- **A comparison** or a selection produces one bit. That bit is measured too, and only when
  the outcome is 1, half of the time, the comparison is computed again to repair the phase.
- **In place or not.** A sum can also overwrite an operand that nobody reads again. This
  saves a register, but undoing it then costs as much as computing it. The backend builds
  both variants of the circuit and keeps the one with the smaller product of qubits and
  Toffoli gates.

The cost report counts every gate on the source line that caused it, also when the gate is
part of the cleanup. A gate that runs only when `k` measured bits are 1 counts as `2^-k`.

## 4. The eigenkit circuit

[eigenkit](https://github.com/eigenorbit/eigenkit) circuits run on simulators, where every
qubit doubles the memory and a gate with many controls costs little. So this backend saves
qubits:

- sums are done in place whenever an operand is free, with multi-controlled X gates and no
  carry register;
- temporaries are undone by running their gates backwards, because the circuit
  representation has no gates that depend on a measurement;
- the output register comes last, so a `bit` result is the last qubit, where eigenkit's
  amplitude estimation expects it.

For `tail` this gives 15 qubits: nine for the inputs, five temporaries and the result.

## 5. How it is tested

- [`tests/reference.py`](../tests/reference.py) is a separate interpreter of the language,
  written with ordinary Python integers and fractions. It shares only the parser with the
  compiler.
- Every test program runs on all its inputs. The test checks the result and the phase,
  that the inputs are unchanged, that every temporary qubit is 0, and for kickmix that the
  reported cost agrees with the simulator's count.
- A generator writes random programs, and hundreds of them run on each backend.
