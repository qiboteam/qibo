from functools import reduce
from operator import mul

import numpy as np
import pytest

from qibo import Circuit, gates
from qibo.backends import construct_backend
from qibo.hamiltonians import Hamiltonian, SymbolicHamiltonian
from qibo.models.error_mitigation import (
    CDR,
    ICS,
    ZNE,
    _trex_expectation,
    get_expectation_val_with_readout_mitigation,
    get_response_matrix,
    sample_clifford_training_circuit,
    sample_training_circuit_cdr,
    vnCDR,
)
from qibo.noise import DepolarizingError, NoiseModel, ReadoutError
from qibo.quantum_info import random_stochastic_matrix
from qibo.result import MeasurementOutcomes
from qibo.symbols import Z


def get_noise_model(error, gate, resp_matrix=None):
    if resp_matrix is None:
        resp_matrix = [False, None]
    noise = NoiseModel()
    noise.add(error, gate)
    if resp_matrix[0]:
        noise.add(ReadoutError(probabilities=resp_matrix[1]), gate=gates.M)

    return noise


def get_circuit(nqubits):
    # Define the circuit
    hz = 0.5
    hx = 0.5
    dt = 0.25
    circuit = Circuit(nqubits, density_matrix=True)
    circuit.add(gates.RZ(q, theta=-2 * hz * dt - np.pi / 2) for q in range(nqubits))
    circuit.add(gates.RX(q, theta=np.pi / 2) for q in range(nqubits))
    circuit.add(gates.RZ(q, theta=-2 * hx * dt + np.pi) for q in range(nqubits))
    circuit.add(gates.RX(q, theta=np.pi / 2) for q in range(nqubits))
    circuit.add(gates.RZ(q, theta=-np.pi / 2) for q in range(nqubits))
    circuit.add(gates.CNOT(q, q + 1) for q in range(0, nqubits - 1, 2))
    circuit.add(gates.RZ(q + 1, theta=-2 * dt) for q in range(0, nqubits - 1, 2))
    circuit.add(gates.CNOT(q, q + 1) for q in range(0, nqubits - 1, 2))
    circuit.add(gates.CNOT(q, q + 1) for q in range(1, nqubits, 2))
    circuit.add(gates.RZ(q + 1, theta=-2 * dt) for q in range(1, nqubits, 2))
    circuit.add(gates.CNOT(q, q + 1) for q in range(1, nqubits, 2))

    return circuit


backend = construct_backend("numpy")
# # Generate random response matrices
resp_matrix_1q = random_stochastic_matrix(
    2, diagonally_dominant=True, seed=2, backend=backend
)
resp_matrix_3q = random_stochastic_matrix(
    8, diagonally_dominant=True, seed=2, backend=backend
)


@pytest.mark.parametrize(
    "nqubits,noise,insertion_gate,readout",
    [
        (3, get_noise_model(DepolarizingError(0.1), gates.CNOT), "CNOT", None),
        (
            3,
            get_noise_model(DepolarizingError(0.1), gates.CNOT),
            "CNOT",
            {"response_matrix": resp_matrix_3q, "ibu_iters": None},
        ),
        (
            3,
            get_noise_model(DepolarizingError(0.1), gates.CNOT),
            "CNOT",
            {"ncircuits": 2},
        ),
        (1, get_noise_model(DepolarizingError(0.1), gates.RX), "RX", None),
        (
            1,
            get_noise_model(DepolarizingError(0.3), gates.RX),
            "RX",
            {"response_matrix": resp_matrix_1q, "ibu_iters": None},
        ),
        (
            1,
            get_noise_model(DepolarizingError(0.3), gates.RX),
            "RX",
            {"response_matrix": resp_matrix_1q, "ibu_iters": 10},
        ),
        (1, get_noise_model(DepolarizingError(0.1), gates.RX), "RX", {"ncircuits": 2}),
    ],
)
@pytest.mark.parametrize("solve", [False, True])
@pytest.mark.parametrize("GUF", [False, True])
def test_zne(backend, nqubits, noise, solve, GUF, insertion_gate, readout):
    """Test that ZNE reduces the noise."""
    if backend.platform == "tensorflow":
        backend.tf.config.threading.set_inter_op_parallelism_threads = 1
        backend.tf.config.threading.set_intra_op_parallelism_threads = 1
    else:
        backend.set_threads(1)

    nmeas = nqubits

    nshots = 30000
    # Define the circuit
    circuit = get_circuit(nqubits)
    circuit_copy = circuit.copy(True)
    # Define the observable
    obs = np.prod([Z(qubit, backend=backend) for qubit in range(nmeas)])
    obs_exact = SymbolicHamiltonian(obs, nqubits=nqubits, backend=backend)
    obs = SymbolicHamiltonian(obs, backend=backend)
    # Noise-free expected value
    exact = obs_exact.expectation(circuit)
    # Noisy expected value without mitigation
    noisy = obs.expectation(noise.apply(circuit), nshots=nshots)

    # Mitigated expected value
    estimate = ZNE(
        circuit=circuit_copy,
        observable=obs,
        noise_levels=np.array(range(4)),
        noise_model=noise,
        nshots=nshots,
        solve_for_gammas=solve,
        global_unitary_folding=GUF,
        insertion_gate=insertion_gate,
        readout=readout,
        backend=backend,
    )

    assert backend.abs(exact - estimate) <= backend.abs(exact - noisy)


@pytest.mark.parametrize("nqubits", [3])
@pytest.mark.parametrize("full_output", [False, True])
@pytest.mark.parametrize(
    "noise,readout",
    [
        (get_noise_model(DepolarizingError(0.1), gates.CNOT), None),
        (
            get_noise_model(DepolarizingError(0.1), gates.CNOT, [True, resp_matrix_3q]),
            {"response_matrix": resp_matrix_3q, "ibu_iters": None},
        ),
        (
            get_noise_model(DepolarizingError(0.1), gates.CNOT, [True, resp_matrix_3q]),
            {"response_matrix": resp_matrix_3q, "ibu_iters": 10},
        ),
        (
            get_noise_model(DepolarizingError(0.1), gates.CNOT, [True, resp_matrix_3q]),
            {"ncircuits": 2},
        ),
    ],
)
@pytest.mark.parametrize("nshots", [None, 10000])
def test_cdr(backend, nqubits, noise, nshots, full_output, readout):
    """Test that CDR reduces the noise."""
    if backend.platform == "tensorflow":
        backend.tf.config.threading.set_inter_op_parallelism_threads = 1
        backend.tf.config.threading.set_intra_op_parallelism_threads = 1
    else:
        backend.set_threads(1)

    nmeas = 1 if nqubits == 1 else nqubits
    # Define the circuit
    circuit = get_circuit(nqubits)
    circuit_copy = circuit.copy(True)
    # Define the observable
    obs = np.prod([Z(qubit, backend=backend) for qubit in range(nmeas)])
    obs_exact = SymbolicHamiltonian(obs, nqubits=nqubits, backend=backend)
    obs = SymbolicHamiltonian(obs, backend=backend)
    # Noise-free expected value
    exact = obs_exact.expectation(circuit)
    # Noisy expected value without mitigation
    noisy = obs.expectation(noise.apply(circuit), nshots=nshots)

    # Mitigated expected value
    estimate = CDR(
        circuit=circuit_copy,
        observable=obs,
        noise_model=noise,
        nshots=nshots,
        n_training_samples=20,
        full_output=full_output,
        readout=readout,
        backend=backend,
    )
    if full_output:
        estimate = estimate[0]

    assert backend.abs(exact - estimate) <= backend.abs(exact - noisy)


@pytest.mark.parametrize("nqubits", [3])
def test_sample_training_circuit(backend, nqubits):
    # Define the circuit
    hz = -2
    hx = 1
    dt = np.pi / 4
    circuit = Circuit(nqubits, density_matrix=True)
    circuit.add(gates.RZ(q, theta=-2 * hz * dt - np.pi / 2) for q in range(nqubits))
    circuit.add(gates.RX(q, theta=np.pi / 2) for q in range(nqubits))
    circuit.add(gates.RZ(q, theta=-2 * hx * dt + np.pi) for q in range(nqubits))
    circuit.add(gates.RX(q, theta=np.pi / 2) for q in range(nqubits))
    circuit.add(gates.RZ(q, theta=-np.pi / 2) for q in range(nqubits))
    circuit.add(gates.CNOT(q, q + 1) for q in range(0, nqubits - 1, 2))
    circuit.add(gates.RZ(q + 1, theta=-2 * dt) for q in range(0, nqubits - 1, 2))
    circuit.add(gates.CNOT(q, q + 1) for q in range(0, nqubits - 1, 2))
    circuit.add(gates.CNOT(q, q + 1) for q in range(1, nqubits, 2))
    circuit.add(gates.RZ(q + 1, theta=-2 * dt) for q in range(1, nqubits, 2))
    circuit.add(gates.CNOT(q, q + 1) for q in range(1, nqubits, 2))
    circuit.add(gates.M(q) for q in range(nqubits))

    with pytest.raises(ValueError):
        sample_training_circuit_cdr(circuit, backend=backend)
    with pytest.raises(ValueError):
        sample_clifford_training_circuit(circuit, backend=backend)


@pytest.mark.parametrize(
    "nqubits,noise,insertion_gate,readout",
    [
        (1, get_noise_model(DepolarizingError(0.1), gates.RX), "RX", None),
        (
            1,
            get_noise_model(DepolarizingError(0.1), gates.RX, [True, resp_matrix_1q]),
            "RX",
            {"response_matrix": resp_matrix_1q, "ibu_iters": 10},
        ),
        (
            1,
            get_noise_model(DepolarizingError(0.1), gates.RX, [True, resp_matrix_1q]),
            "RX",
            {"ncircuits": 2},
        ),
    ],
)
@pytest.mark.parametrize("full_output", [False, True])
def test_vncdr(backend, nqubits, noise, full_output, insertion_gate, readout):
    """Test that vnCDR reduces the noise."""
    if backend.platform == "tensorflow":
        backend.tf.config.threading.set_inter_op_parallelism_threads = 1
        backend.tf.config.threading.set_intra_op_parallelism_threads = 1
    else:
        backend.set_threads(1)

    nshots = 30000

    # Define the circuit
    circuit = get_circuit(nqubits)
    circuit_copy = circuit.copy(True)
    # Define the observable
    obs = np.prod([Z(qubit, backend=backend) for qubit in range(nqubits)])
    obs = SymbolicHamiltonian(obs, backend=backend)
    # Noise-free expected value
    exact = obs.expectation(circuit)
    # Noisy expected value without mitigation
    noisy = obs.expectation(noise.apply(circuit), nshots=nshots)

    # Mitigated expected value
    estimate = vnCDR(
        circuit=circuit_copy,
        observable=obs,
        noise_levels=range(3),
        noise_model=noise,
        nshots=nshots,
        n_training_samples=20,
        insertion_gate=insertion_gate,
        full_output=full_output,
        readout=readout,
        backend=backend,
    )
    if full_output:
        estimate = estimate[0]

    assert backend.abs(exact - estimate) <= backend.abs(exact - noisy)


def test_zne_exact_simulation(backend):
    """ZNE with ``nshots=None`` uses exact (statevector) simulation."""
    nqubits = 1
    noise = get_noise_model(DepolarizingError(0.1), gates.RX)
    circuit = get_circuit(nqubits)
    obs = backend.prod([Z(qubit, backend=backend) for qubit in range(nqubits)])
    obs = SymbolicHamiltonian(obs, backend=backend)
    estimate = ZNE(
        circuit=circuit,
        observable=obs,
        noise_levels=backend.arange(4),
        noise_model=noise,
        nshots=None,
        insertion_gate="RX",
        readout=None,
        backend=backend,
    )
    assert np.isfinite(estimate)


def test_vncdr_exact_simulation(backend):
    """vnCDR with ``nshots=None`` uses exact (statevector) simulation."""
    nqubits = 1
    noise = get_noise_model(DepolarizingError(0.1), gates.RX)
    circuit = get_circuit(nqubits)
    obs = backend.prod([Z(qubit, backend=backend) for qubit in range(nqubits)])
    obs = SymbolicHamiltonian(obs, backend=backend)
    estimate = vnCDR(
        circuit=circuit,
        observable=obs,
        noise_levels=range(3),
        noise_model=noise,
        nshots=None,
        n_training_samples=5,
        insertion_gate="RX",
        readout=None,
        backend=backend,
    )
    assert np.isfinite(estimate)


@pytest.mark.parametrize("weight", [-1.0, 0.0, 2.0])
def test_trex_weighted_pauli(backend, weight):
    circuit = Circuit(1, density_matrix=True)
    circuit.add(gates.X(0))
    circuit.add(gates.M(0))
    observable = Hamiltonian(1, np.diag([weight, -weight]), backend=backend)
    result = get_expectation_val_with_readout_mitigation(
        circuit,
        observable,
        NoiseModel(),
        nshots=64,
        readout={"ncircuits": 4},
        seed=13,
        backend=backend,
    )
    assert result == -weight


@pytest.mark.parametrize("dense", [True, False])
def test_trex_sum(backend, dense):
    # The complete observable has zero expectation on the calibration state.
    circuit = Circuit(2, density_matrix=True)
    circuit.add(gates.X(0))
    z0, z1 = Z(0, backend=backend), Z(1, backend=backend)
    observable = SymbolicHamiltonian(3 - 2 * z0 - z0 * z1, backend=backend)
    if dense:
        observable = observable.dense
    result = get_expectation_val_with_readout_mitigation(
        circuit,
        observable,
        NoiseModel(),
        nshots=64,
        readout={"ncircuits": 4},
        seed=13,
        backend=backend,
    )
    assert result == 6.0


@pytest.mark.parametrize("dense", [True, False])
def test_trex_distinct_parity_scales(backend, dense):
    # Bit-flip probabilities 1/4 and 1/8 give different parity scales.
    # The target distribution is the reference with the first bit flipped.
    def outcomes(counts):
        return MeasurementOutcomes.from_frequencies(
            counts,
            nqubits=2,
            backend=backend,
        )

    target = outcomes({0: 7, 1: 1, 2: 21, 3: 3})
    reference = outcomes({0: 21, 1: 3, 2: 7, 3: 1})
    z0, z1 = Z(0, backend=backend), Z(1, backend=backend)
    observable = SymbolicHamiltonian(2 + z0 - 2 * z1 + 3 * z0 * z1, backend=backend)
    if dense:
        observable = observable.dense
    assert _trex_expectation(observable, target, reference) == -4.0
    with pytest.raises(ValueError, match="Zero TREX calibration"):
        _trex_expectation(observable, target, outcomes({0: 1, 2: 1}))


def test_trex_measurement_order(backend):
    from scipy.sparse import csr_matrix

    from qibo.symbols import X

    # Qubit zero is the rightmost measured bit and is in state |1>.
    target = MeasurementOutcomes.from_frequencies(
        {"01": 1}, qubits=(1, 0), backend=backend
    )
    reference = MeasurementOutcomes.from_frequencies(
        {"00": 1}, qubits=(1, 0), backend=backend
    )
    observable = Hamiltonian(
        2, csr_matrix(np.diag([1.0, 3.0, -3.0, -1.0])), backend=backend
    )
    assert _trex_expectation(observable, target, reference) == -3.0
    with pytest.raises(NotImplementedError, match="not diagonal"):
        _trex_expectation(
            Hamiltonian(2, np.ones((4, 4)), backend=backend), target, reference
        )
    with pytest.raises(NotImplementedError, match="Pauli Z"):
        _trex_expectation(
            SymbolicHamiltonian(X(0, backend=backend), backend=backend),
            target,
            reference,
        )


def test_trex_identity(backend):
    from qibo.symbols import I

    circuit = Circuit(1, density_matrix=True)
    observable = SymbolicHamiltonian(2 * I(0, backend=backend), backend=backend)
    assert (
        get_expectation_val_with_readout_mitigation(
            circuit, observable, readout={"ncircuits": 4}, backend=backend
        )
        == 2.0
    )


@pytest.mark.parametrize("nqubits,nmeas", [(3, 2)])
@pytest.mark.parametrize("method", ["response_matrix", "randomized"])
@pytest.mark.parametrize("ibu_iters", [None, 10])
def test_readout_mitigation(backend, nqubits, nmeas, method, ibu_iters):
    if backend.platform == "tensorflow":
        backend.tf.config.threading.set_inter_op_parallelism_threads = 1
        backend.tf.config.threading.set_intra_op_parallelism_threads = 1
    else:
        backend.set_threads(1)
    nshots = 10000
    p = random_stochastic_matrix(
        2**nmeas, diagonally_dominant=True, seed=5, backend=backend
    )
    noise = NoiseModel()
    noise.add(ReadoutError(probabilities=p), gate=gates.M)
    if method == "response_matrix":
        response = get_response_matrix(
            nmeas, None, noise, nshots=nshots, backend=backend
        )
        readout = {"response_matrix": response, "ibu_iters": ibu_iters}
    elif method == "randomized":
        readout = {"ncircuits": 10}
    # Define the observable
    obs = np.prod([Z(qubit, backend=backend) for qubit in range(nmeas)])
    obs = SymbolicHamiltonian(obs, backend=backend)
    # get noise free expected val
    circuit = get_circuit(nqubits)
    circuit_copy = circuit.copy(True)
    true_val = obs.expectation(circuit, nshots=nshots)
    # get noisy expected val
    circuit.add(gates.M(*range(nmeas)))
    qubits = [term.target_qubits for term in obs.terms]
    coefficients = [term.coefficient.real for term in obs.terms]
    noisy_val = obs.backend.exp_value_diagonal_observable_symbolic_from_samples(
        noise.apply(circuit), obs.nqubits, qubits, coefficients, nshots=nshots
    )

    mit_val = get_expectation_val_with_readout_mitigation(
        circuit_copy, obs, noise, nshots, readout, backend=backend
    )

    assert backend.abs(true_val - mit_val) <= backend.abs(true_val - noisy_val)


@pytest.mark.parametrize("nqubits", [3])
@pytest.mark.parametrize("full_output", [False, True])
@pytest.mark.parametrize(
    "noise,readout",
    [
        (get_noise_model(DepolarizingError(0.1), gates.CNOT), None),
        (
            get_noise_model(DepolarizingError(0.1), gates.CNOT, [True, resp_matrix_3q]),
            {"response_matrix": resp_matrix_3q, "ibu_iters": None},
        ),
        (
            get_noise_model(DepolarizingError(0.1), gates.CNOT, [True, resp_matrix_3q]),
            {"response_matrix": resp_matrix_3q, "ibu_iters": 10},
        ),
        (
            get_noise_model(DepolarizingError(0.1), gates.CNOT, [True, resp_matrix_3q]),
            {"ncircuits": 2},
        ),
    ],
)
@pytest.mark.parametrize("nshots", [None, 2000])
def test_ics(backend, nqubits, noise, full_output, readout, nshots):
    backend.set_dtype("complex128")

    if backend.platform == "tensorflow":
        backend.engine.config.threading.set_inter_op_parallelism_threads = 1
        backend.engine.config.threading.set_intra_op_parallelism_threads = 1
    else:
        backend.set_threads(1)

    """Test that ICS reduces the noise."""
    # Define the circuit
    circuit = get_circuit(nqubits)
    circuit_copy = circuit.copy(True)
    # Define the observable
    obs = reduce(mul, [Z(qubit, backend=backend) for qubit in range(nqubits)])
    obs_exact = SymbolicHamiltonian(obs, nqubits=nqubits, backend=backend)
    obs = SymbolicHamiltonian(obs, backend=backend)
    # Noise-free expected value
    exact = obs_exact.expectation(circuit)
    # Noisy expected value without mitigation
    noisy = obs.expectation(noise.apply(circuit), nshots=nshots)

    # Mitigated expected value
    np.random.seed(8)
    backend.set_seed(8)
    estimate = ICS(
        circuit=circuit_copy,
        observable=obs,
        noise_model=noise,
        nshots=nshots,
        n_training_samples=10,
        full_output=full_output,
        readout=readout,
        backend=backend,
    )
    if full_output:
        estimate = estimate[0]

    assert backend.abs(exact - estimate) <= backend.abs(exact - noisy)
