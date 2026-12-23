# undoket

[![PyPI](https://img.shields.io/pypi/v/undoket)](https://pypi.org/project/undoket/)
[![CI](https://github.com/eigenorbit/undoket/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/eigenorbit/undoket/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/eigenorbit/undoket/blob/main/LICENSE)
[![Status](https://img.shields.io/badge/status-experimental-orange)](https://github.com/eigenorbit/undoket#status)

**Write an ordinary function. Get a quantum circuit, and its cost line by line.**

undoket is a small language for reversible computing by [EigenOrbit](https://eigenorbit.com).
You write a pure function on fixed-width numbers. The compiler turns it into a circuit
that maps `|x>|0>` to `|x>|f(x)>`, returns every temporary qubit to `|0>`, and reports how
many qubits and Toffoli gates each line of your source costs.

The name is *undo* plus *ket*, the word for a quantum state such as `|0>`: the
compiler undoes every temporary value for you.

> **undoket is an experiment, not a product.** It is not actively maintained: there is no
> support, and issues and pull requests may stay unanswered. You are welcome to use it,
> learn from it and fork it under the Apache License 2.0.

```rust
const LIMIT: u6 = 28;

fn loss(x1: u3, x2: u3, x3: u3) -> u6 {
    3 * (x1 as u6) + 2 * (x2 as u6) + (x3 as u6)
}

fn tail(x1: u3, x2: u3, x3: u3) -> bit {
    loss(x1, x2, x3) >= LIMIT
}
```

```
$ undoket cost examples/portfolio_tail.undo
 line  qubits    Toffoli  source
    6      25         12  3 * (x1 as u6) + 2 * (x2 as u6) + (x3 as u6)
    9      10          0  fn tail(x1: u3, x2: u3, x3: u3) -> bit {
   10      27          3  loss(x1, x2, x3) >= LIMIT
total      27         15
```

## Why

Many quantum algorithms, such as amplitude estimation, need an oracle: a circuit that
computes a classical function on many inputs at once. Writing one by hand is slow
and easy to get wrong, so demonstrations often compute the answers classically and load
them into the circuit. undoket is a way to write the oracle itself.

- **You write arithmetic, not gates.** Sums, products, comparisons, `if` and function
  calls. No qubit numbers and no carry bits.
- **Temporary qubits are cleaned up for you.** Leftover temporaries can ruin the
  interference that a larger algorithm relies on, and you do not have to undo them by hand.
- **The cost is visible while you write.** `undoket cost` shows qubits and Toffoli gates for
  every source line, with the cleanup included, so you can see which line to change.
- **One source, two targets.** A circuit for fault-tolerant cost estimates, and a compact
  one for a simulator.
- **Mistakes are errors.** Types have a fixed width, a number that does not fit is
  rejected, and every error names the source line.

## Install

```bash
pip install "undoket[eigenkit]"
```

undoket runs on Python 3.12, 3.13 and 3.14. It installs
[kickmix](https://pypi.org/project/kickmix/), the circuit library of Google's Qualtran
project. The `eigenkit` extra adds [eigenkit](https://github.com/eigenorbit/eigenkit), and
is needed for that target only.

## Use

Save a program as `f.undo`, then:

```bash
undoket cost f.undo                              # the cost of every line
undoket build f.undo --target kickmix -o f.kmx   # a kickmix text circuit
undoket build f.undo --target eigenkit -o f.py   # a Python module with an eigenkit circuit
```

Or from Python:

```python
import undoket

source = "fn f(a: u3, b: u3) -> bit { a + b == 5 }"
compiled = undoket.compile(source, target="eigenkit")
compiled.circuit  # an eigenkit CircuitBuilder
compiled.inputs  # the qubits of every parameter, least significant first
compiled.output  # the qubits of the result
```

The language also has fixed-point numbers, truncated products, conditional shifts and
`phase(e)`, which multiplies the amplitude by `exp(2 pi i e)`:

```rust
// The phase x^2 / 2 of a turn, or x^2 when `double` is 1.
fn kick(x: u0.6, double: bit) {
    let half = (square(x) as u0.12) >> 1;
    phase(if double { half << 1 } else { half });
}
```

## Example: the tail risk of a portfolio

[`examples/portfolio_tail.py`](https://github.com/eigenorbit/undoket/blob/main/examples/portfolio_tail.py) estimates the probability that
a portfolio of three correlated assets loses 28 units or more, with iterative amplitude
estimation from eigenkit. The circuit itself computes the loss and compares it with the
limit, instead of loading an answer computed in advance:

| Oracle | Qubits | Who compares the loss with the limit |
|---|---|---|
| answer loaded in advance | 10 | numpy, for all 512 outcomes |
| built by undoket | 15 | the circuit |

Both give the same probability, 0.0818 in an exact simulation. The example shows what an
honest oracle costs. It is not a speedup: the joint distribution is still prepared
classically, and a sum over 512 outcomes is instant on a laptop.

## How it works

1. The parser and the type checker reject wrong programs with a line number.
2. The program becomes a short list of operations on bits. Constants, casts, shifts by a
   constant and `not` disappear here, because they only rename bits.
3. A backend writes the gates, copies out the result, and undoes every temporary value.
   The kickmix backend does this with measurements where it can, which is about half the
   price. The eigenkit backend runs the computation backwards.

[How undoket works](https://github.com/eigenorbit/undoket/blob/main/docs/how-it-works.md) follows the program above through all the steps. The
[language reference](https://github.com/eigenorbit/undoket/blob/main/docs/spec.md) describes the syntax, the types and the rounding rules.

## Limits

- No loops, signed numbers, tables or recursion. Calls are inlined.
- You cannot set a limit on the number of qubits.
- The circuits are correct and reasonably compact, not optimal. Circuits tuned by hand
  for one task can be many times cheaper.
- There is no proof of correctness. The tests run every operator and hundreds of random
  programs on both targets, and compare the result, the phase, the restored inputs and
  the clean temporary qubits with an interpreter written separately.

## Related work

Turning an ordinary function into a reversible circuit is an old idea:
[Quipper](https://arxiv.org/abs/1304.3390) and [Revs](https://arxiv.org/abs/1510.00377)
did it years ago, and [Bennett.jl](https://github.com/tobiasosborne/Bennett.jl) and
[oracq](https://arxiv.org/abs/2610.41431) do it today. [Silq](https://silq.ethz.ch),
[Qrisp](https://qrisp.eu) and [Qmod](https://docs.classiq.io) also uncompute temporaries
automatically. Q#, [Qualtran](https://arxiv.org/abs/2409.04643) and Qrisp can erase AND
gates by [measurement](https://arxiv.org/abs/1709.06648), and
[MBUndo](https://arxiv.org/abs/2611.02345) does it for finished circuits. undoket puts these
ideas into a small language: it erases whole comparisons and selections by measurement
automatically, and shows the cost of every source line.

## Status

Experimental and not actively maintained. The version stays below 1.0, which means that any
release may change the language. See [CONTRIBUTING.md](https://github.com/eigenorbit/undoket/blob/main/CONTRIBUTING.md) for how to run the
tests, and [SECURITY.md](https://github.com/eigenorbit/undoket/blob/main/SECURITY.md) for how to report a security problem.

## License

undoket is licensed under the [Apache License 2.0](https://github.com/eigenorbit/undoket/blob/main/LICENSE).
