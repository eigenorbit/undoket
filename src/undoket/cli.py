"""The `undoket` command."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import UndoketError, compile


def _cost_table(source: str, name: str | None) -> str:
    cost = compile(source, "kickmix", name).cost
    lines = source.split("\n")  # splitlines() also breaks at a form feed or U+2028
    rows = [("line", "qubits", "Toffoli", "source")]
    rows += [
        (n, c.qubits, f"{c.toffoli:.15g}", lines[n - 1].strip()) for n, c in cost.items()
    ]
    peak, total = (
        max(c.qubits for c in cost.values()),
        sum(c.toffoli for c in cost.values()),
    )
    rows.append(("total", peak, f"{total:.15g}", ""))
    return "\n".join(f"{a:>5}  {b:>6}  {c:>9}  {d}".rstrip() for a, b, c, d in rows)


def _python_module(circuit, source: Path) -> str:
    lines = [
        f"# Built by undoket from {source.name!r}.",
        "from eigenkit import CircuitBuilder",
        "",
        f"circuit = CircuitBuilder(n_qubits={circuit.n_qubits})",
    ]
    for gate in circuit.build().gates:
        method = "phase_shift" if gate.name == "PhaseShift" else gate.name.lower()
        args = [repr(angle.value) for angle in gate.params] + [
            str(q) for q in gate.qubits
        ]
        lines.append(f"circuit.{method}({', '.join(args)})")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="undoket", description="Compile undoket programs."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write the circuit of a function")
    build.add_argument("--target", choices=("kickmix", "eigenkit"), required=True)
    build.add_argument("-o", dest="output", type=Path, required=True)
    cost = commands.add_parser(
        "cost", help="report qubits and Toffoli gates by source line"
    )
    for command in (build, cost):
        command.add_argument("file", type=Path)
        command.add_argument(
            "--fn", help="the function to compile, by default the last one"
        )
    args = parser.parse_args(argv)

    try:
        source = args.file.read_text(encoding="utf-8")
        if args.command == "cost":
            print(_cost_table(source, args.fn))
        else:
            circuit = compile(source, args.target, args.fn).circuit
            # Not circuit.to_file, which does not notice a full disk.
            kickmix = args.target == "kickmix"
            text = f"{circuit}\n" if kickmix else _python_module(circuit, args.file)
            args.output.write_text(text, encoding="utf-8")
    except UndoketError as error:
        print(f"{args.file}: {error}", file=sys.stderr)
        return 1
    except (OSError, UnicodeError, ModuleNotFoundError) as error:
        print(f"undoket: {args.file}: {error}", file=sys.stderr)
        return 1
    return 0
