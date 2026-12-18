"""Tests for the Quantum Amplitude Estimation circuit defined in `qibo/models/algorithms/qae.py`."""

import math

import pytest

from qibo import Circuit, gates, models
from qibo.models import QAE, BAE
from qibo.quantum_info import estimate_binary_amplitude, estimate_phase


def _flagged_problem(amplitude):
    # three qubits, with the amplitude of |00> in the first two qubits
    algorithm = Circuit(3)
    algorithm.add(gates.RY(0, theta=2 * math.acos(amplitude)))
    algorithm.add(gates.H(2))
    algorithm.add(gates.CNOT(0, 1))
    return algorithm


def _one_qubit_problem(theta):
    # state cos(theta) |0> + sin(theta) |1>, with the good state |1>
    algorithm = Circuit(1)
    algorithm.add(gates.RY(0, theta=2 * theta))
    oracle = Circuit(1)
    oracle.add(gates.Z(0))
    return algorithm, oracle


def _grover_problem():
    # uniform superposition of 2 qubits, with the good state |11>, so that a = 1 / 4
    algorithm = Circuit(2)
    algorithm.add(gates.H(qubit) for qubit in range(2))
    oracle = Circuit(2)
    oracle.add(gates.CZ(0, 1))
    return algorithm, oracle


def _estimate(backend, circuit, nqubits_counting):
    qubits = list(range(nqubits_counting))
    probabilities = backend.execute_circuit(circuit).probabilities(qubits)
    return math.sin(math.pi * estimate_phase(probabilities)) ** 2


@pytest.mark.parametrize("method", ["qae", "sampling"])
@pytest.mark.parametrize("amplitude,expected", [(0.2, 0), (0.6, 1)])
def test_BAE(backend, method, amplitude, expected):
    """The decision is zero below the lower threshold and one above the upper threshold."""
    backend.set_seed(17)
    algorithm = _flagged_problem(amplitude)

    circuit, nshots = BAE(
        algorithm, 2, 0.3, 0.5, 1e-3, method=method
    )
    result = backend.execute_circuit(circuit, nshots=nshots)

    assert nshots % 2 == 1
    assert estimate_binary_amplitude(result, 0.3, 0.5, method=method) == expected


@pytest.mark.parametrize("expected", [0, 1])
def test_BAE_certain(backend, expected):
    """A single sample is enough to tell an amplitude of zero from an amplitude of one."""
    algorithm = Circuit(1)
    if expected == 0:
        algorithm.add(gates.X(0))

    circuit, nshots = BAE(
        algorithm, 1, 0.0, 1.0, 1e-3, method="sampling"
    )
    result = backend.execute_circuit(circuit, nshots=nshots)

    assert nshots == 1
    assert estimate_binary_amplitude(result, 0.0, 1.0, method="sampling") == expected


@pytest.mark.parametrize("density_matrix", [False, True])
@pytest.mark.parametrize("measure", [False, True])
@pytest.mark.parametrize("method", ["qae", "sampling"])
def test_BAE_circuit(backend, method, measure, density_matrix):
    """The circuit is the QAE with the zero-register oracle, or the algorithm itself."""
    algorithm = _flagged_problem(0.6)

    circuit, _ = BAE(
        algorithm,
        2,
        0.3,
        0.5,
        1e-3,
        method=method,
        measure=measure,
        density_matrix=density_matrix,
    )

    # t = ceil(log2(4 pi / 0.2)) = 6 counting qubits for the amplitude estimation
    nqubits_counting = 6 if method == "qae" else 0
    measured = nqubits_counting if method == "qae" else 2
    assert circuit.nqubits == nqubits_counting + algorithm.nqubits
    assert circuit.density_matrix is density_matrix
    assert len(circuit.measurements) == int(measure)
    if measure:
        assert circuit.measurements[0].qubits == tuple(range(measured))


def test_BAE_errors():
    algorithm = Circuit(1)
    algorithm.add(gates.H(0))
    measured = Circuit(1)
    measured.add(gates.M(0))

    with pytest.raises(TypeError):
        BAE(algorithm.queue, 1, 0.2, 0.4, 0.1)
    with pytest.raises(ValueError):
        BAE(measured, 1, 0.2, 0.4, 0.1)
    with pytest.raises(ValueError):
        BAE(algorithm, 1, 0.2, 0.4, 0.1, method="mlqae")
    for nauxiliary in (0, 2):
        with pytest.raises(ValueError):
            BAE(algorithm, nauxiliary, 0.2, 0.4, 0.1)
    for gamma0, gamma1 in ((0.4, 0.4), (-0.1, 0.4), (0.2, 1.1)):
        with pytest.raises(ValueError):
            BAE(algorithm, 1, gamma0, gamma1, 0.1)
    for delta in (0.0, 1.0):
        with pytest.raises(ValueError):
            BAE(algorithm, 1, 0.2, 0.4, delta)


def test_BAE_exports():
    """The function is available from ``qibo.models``."""
    assert models.BAE is BAE


@pytest.mark.parametrize("density_matrix", [False, True])
@pytest.mark.parametrize("numerator", [0, 1, 3])
@pytest.mark.parametrize("nqubits_counting", [3, 4])
def test_qae_exact(backend, nqubits_counting, numerator, density_matrix):
    theta = math.pi * numerator / 2**nqubits_counting
    algorithm, oracle = _one_qubit_problem(theta)

    circuit = QAE(
        algorithm,
        oracle,
        nqubits_counting,
        measure=False,
        density_matrix=density_matrix,
    )
    assert circuit.nqubits == nqubits_counting + 1
    assert circuit.density_matrix == density_matrix

    estimate = _estimate(backend, circuit, nqubits_counting)
    backend.assert_allclose(estimate, math.sin(theta) ** 2, atol=1e-8)


@pytest.mark.parametrize("nqubits_counting", [4, 6])
@pytest.mark.parametrize("problem", ["one_qubit", "grover"])
def test_qae_error_bound(backend, nqubits_counting, problem):
    if problem == "one_qubit":
        theta = 0.4
        algorithm, oracle = _one_qubit_problem(theta)
    else:
        theta = math.pi / 6
        algorithm, oracle = _grover_problem()

    amplitude = math.sin(theta) ** 2
    dimension = 2**nqubits_counting

    circuit = QAE(algorithm, oracle, nqubits_counting, measure=False)
    assert circuit.nqubits == nqubits_counting + algorithm.nqubits

    estimate = _estimate(backend, circuit, nqubits_counting)
    bound = (
        2 * math.pi * math.sqrt(amplitude * (1 - amplitude)) / dimension
        + math.pi**2 / dimension**2
    )
    assert abs(estimate - amplitude) <= bound


@pytest.mark.parametrize("measure", [False, True])
def test_qae_measure(backend, measure):
    algorithm, oracle = _one_qubit_problem(math.pi / 8)
    circuit = QAE(algorithm, oracle, 3, measure=measure)

    assert len(circuit.measurements) == int(measure)
    if measure:
        frequencies = backend.execute_circuit(circuit, nshots=50).frequencies()
        assert sum(frequencies.values()) == 50
        assert set(frequencies) <= {"001", "111"}


def test_qae_errors():
    algorithm, oracle = _one_qubit_problem(0.3)

    with pytest.raises(TypeError):
        QAE(gates.H(0), oracle, 3)

    with pytest.raises(ValueError):
        QAE(algorithm, Circuit(2), 3)

    with pytest.raises(ValueError):
        QAE(algorithm, oracle, 0)
