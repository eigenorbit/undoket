import runpy
from pathlib import Path

import numpy as np
import pytest


EXAMPLE = Path(__file__).parent.parent / "examples" / "portfolio_tail.py"
example = runpy.run_path(str(EXAMPLE))


@pytest.mark.parametrize("limit", [0, 1, 17, 28, 41, 42, 43, 63])
def test_exact_probability_equals_the_classical_sum(limit):
    joint = example["joint_distribution"]()
    oracle = example["tail_oracle"](joint, limit)
    simulated = example["ancilla_probability"](oracle)
    assert abs(simulated - example["classical_tail"](joint, limit)) < 1e-12


def test_the_loaded_answer_gives_the_same_probability_with_fewer_qubits():
    joint = example["joint_distribution"]()
    loaded, computed = (
        example["loaded_oracle"](joint, 28),
        example["tail_oracle"](joint, 28),
    )
    probability = example["ancilla_probability"]
    assert abs(probability(loaded) - probability(computed)) < 1e-12
    assert (loaded.n_qubits, computed.n_qubits) == (10, 15)


def test_the_assets_are_correlated():
    joint = example["joint_distribution"]()
    assert joint.shape == (8, 8, 8) and joint.sum() == pytest.approx(1, abs=1e-12)
    independent = np.einsum("i,j->ij", joint.sum((1, 2)), joint.sum((0, 2)))
    assert np.abs(joint.sum(2) - independent).max() > 0.01


def test_the_iqae_interval_covers_the_true_value(capsys):
    example["main"]()
    joint = example["joint_distribution"]()
    truth = example["classical_tail"](joint, 28)
    result = example["estimate"](example["tail_oracle"](joint, 28))
    low, high = result.confidence_interval
    assert result.success and low <= truth <= high
    assert "covers the true value: yes" in capsys.readouterr().out
