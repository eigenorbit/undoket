"""Gates on named bits, shared by the backends."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

from .ir import ONE, ZERO, Lit, Value


# ("x", target) and ("cx", control, target). The kickmix backend adds
# ("and", lit, lit, target), where the target starts in |0>, its inverse "unand",
# ("ccx", lit, lit, target) and ("cswap", lit, bit, bit).
# Bits are named by integers, as in the SSA form.
Gate = tuple


def xor(lit: Lit, target: int) -> list[Gate]:
    """target ^= lit"""
    gates = [] if lit.id == -1 else [("cx", lit.id, target)]
    return gates + [("x", target)] * lit.neg


def equality_terms(
    a: Value, b: Value, scratch: Callable[[], int]
) -> tuple[list[Gate], list[Lit]]:
    """Gates after which a == b is the AND of the returned literals."""
    gates, terms = [], []
    uses = Counter(lit.id for lit in a + b)
    for x, y in zip(a, b):
        if y == ONE:
            terms.append(x)
            continue
        if uses[x.id] > 1:
            x, y = y, x
        if uses[x.id] == 1:  # nothing else reads this bit, compare in place
            gates.append(("cx", y.id, x.id))
            terms.append(Lit(x.id, not x.neg ^ y.neg))
        else:
            bit = scratch()
            gates += xor(x, bit) + xor(y, bit)
            terms.append(~Lit(bit))
    return gates, terms


def cycles(after: Value, before: Value) -> list[list[int]]:
    """The cycles of a permutation: every position takes the value of the next one.

    `after` holds the literals of `before` in another order. Zeros are all alike, so
    they are matched to close every chain on itself, which gives the most cycles and
    the fewest swaps.
    """
    place = {lit: i for i, lit in enumerate(before) if lit != ZERO}
    source = {i: place[lit] for i, lit in enumerate(after) if lit != ZERO}
    taker = {j: i for i, j in source.items()}
    for i, lit in enumerate(after):
        if lit == ZERO:
            end = i
            while end in taker:
                end = taker[end]
            source[i] = end
            taker[end] = i
    found, seen = [], set()
    for start in source:
        cycle = []
        while start not in seen:
            seen.add(start)
            cycle.append(start)
            start = source[start]
        if len(cycle) > 1:
            found.append(cycle)
    return found
