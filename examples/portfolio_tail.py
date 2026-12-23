"""Tail risk of a portfolio, with the loss and the threshold computed by the circuit.

The joint distribution of the three assets is loaded with `AmplitudeEncoding`. The
question "is 3 x1 + 2 x2 + x3 at least LIMIT?" is not answered in advance on a
classical computer: it is the circuit that undoket builds from `portfolio_tail.undo`.

Run it with `python examples/portfolio_tail.py`.
"""

from pathlib import Path

import numpy as np
from eigenkit import Circuit
from eigenkit.algorithms import IQAE
from eigenkit.core.blocks import AmplitudeEncoding, assemble

import undoket


SOURCE = Path(__file__).with_name("portfolio_tail.undo").read_text(encoding="utf-8")
LIMIT = 28
WEIGHTS = (3, 2, 1)
MEAN = (2.5, 3.0, 3.5)
DEVIATION = (1.5, 1.8, 2.0)
CORRELATION = 0.4


def joint_distribution() -> np.ndarray:
    """A correlated normal distribution on the grid of 8 x 8 x 8 loss levels."""
    grid = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), axis=-1)
    z = (grid - np.array(MEAN)) / np.array(DEVIATION)
    correlation = np.full((3, 3), CORRELATION) + (1 - CORRELATION) * np.eye(3)
    weight = np.exp(-0.5 * np.einsum("...i,ij,...j", z, np.linalg.inv(correlation), z))
    return weight / weight.sum()


def classical_tail(joint: np.ndarray, limit: int) -> float:
    """The probability of a loss of at least `limit`, by summing over all outcomes."""
    x = np.indices(joint.shape)
    return float(joint[np.tensordot(WEIGHTS, x, axes=1) >= limit].sum())


def loaded_oracle(joint: np.ndarray, limit: int):
    """The usual shortcut: the comparison is done in numpy, and its answer is loaded."""
    loss = np.tensordot(WEIGHTS, np.indices(joint.shape), axes=1)
    state = np.stack([joint * (loss < limit), joint * (loss >= limit)], axis=-1)
    return assemble([AmplitudeEncoding(np.sqrt(state.ravel()))])


def tail_oracle(joint: np.ndarray, limit: int):
    """The circuit whose last qubit is 1 with the probability of the tail."""
    source = SOURCE.replace(f"LIMIT: u6 = {LIMIT}", f"LIMIT: u6 = {limit}")
    compiled = undoket.compile(source, target="eigenkit", name="tail")
    return assemble([AmplitudeEncoding(np.sqrt(joint.ravel())), compiled.circuit])


def ancilla_probability(oracle) -> float:
    """The exact probability of 1 on the last qubit, from the numpy simulator."""
    return float(Circuit(oracle).probabilities(np.zeros(0))[1::2].sum())


def estimate(oracle):
    return IQAE(
        epsilon=0.005, alpha=0.05, n_qubits=oracle.n_qubits, random_state=0
    ).solve(oracle)


def main() -> None:
    joint = joint_distribution()
    oracle = tail_oracle(joint, LIMIT)
    truth, simulated = classical_tail(joint, LIMIT), ancilla_probability(oracle)
    result = estimate(oracle)
    low, high = result.confidence_interval

    print(f"P(3 x1 + 2 x2 + x3 >= {LIMIT})")
    print(f"  classical sum          {truth:.15f}")
    print(
        f"  exact, from the state  {simulated:.15f}  (difference {abs(simulated - truth):.1e})"
    )
    print(f"  amplitude estimation   {result.estimation:.4f}  in [{low:.4f}, {high:.4f}]")
    print(f"  covers the true value: {'yes' if low <= truth <= high else 'no'}")
    print(
        f"  oracle: {oracle.n_qubits} qubits, {len(oracle.gates)} gates, "
        f"{result.n_oracle_calls} calls"
    )
    loaded = loaded_oracle(joint, LIMIT)
    print(
        f"  for comparison, with the answer loaded in advance: {loaded.n_qubits} qubits, "
        f"but {joint.size} losses compared in numpy"
    )


if __name__ == "__main__":
    main()
