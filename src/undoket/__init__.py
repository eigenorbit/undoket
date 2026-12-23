"""undoket: write an ordinary function, get a quantum circuit."""

from .ir import Compiled, LineCost, lower
from .syntax import UndoketError, parse


__all__ = ["Compiled", "LineCost", "UndoketError", "compile"]


def compile(
    source: str, target: str = "kickmix", name: str | None = None, **options
) -> Compiled:
    """Compile one function of a program, by default the last one.

    Args:
        source: The text of the program.
        target: `"kickmix"` or `"eigenkit"`. The package of the target must be installed.
        name: The function to compile.
        options: For kickmix, `reuse`: whether sums and conditional shifts overwrite
            operands that nothing reads any more. By default both variants are built,
            and the one with the smaller product of qubits and Toffoli gates is kept.
    """
    function = lower(parse(source), name)
    if target == "kickmix":
        from .kickmix_backend import compile_kickmix

        return compile_kickmix(function, **options)
    if target == "eigenkit":
        from .eigenkit_backend import compile_eigenkit

        return compile_eigenkit(function, **options)
    raise ValueError(f"unknown target {target!r}")
