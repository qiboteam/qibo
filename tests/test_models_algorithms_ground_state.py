"""Tests for the ground energy search of ``qibo.models.algorithms.ground_state``."""

import pytest

from qibo import Circuit, gates, hamiltonians, models
from qibo.models import (
    block_encoding_circuit,
    ground_energy_search,
    ground_state_preparation,
    low_energy_state_preparation,
)
from qibo.models.algorithms.ground_state import _binary_search


@pytest.mark.parametrize("window", ["zero", "one", "parity", "antiparity"])
@pytest.mark.parametrize("energy", [0.3, 2.5, 7.0, 7.5, 8.5, 11.9, 15.6])
def test_binary_search(window, energy):
    """The indices bracket the energy on a grid of integers whenever each bit is correct
    outside the window of width two around its index, as in Table 2 of Lin and Tong."""
    calls = []

    def decide(index):
        calls.append(index)
        if energy <= index - 1:
            return 1
        if energy >= index + 1:
            return 0
        # inside the window, any bit is allowed
        rules = {"zero": 0, "one": 1, "parity": index % 2, "antiparity": 1 - index % 2}
        return rules[window]

    lower, upper = _binary_search(decide, 16)

    assert lower < energy < upper
    assert upper - lower <= 3
    # at most two bits per step, and at most ceil(log2(16)) = 4 steps
    assert len(calls) <= 8


@pytest.mark.parametrize("ngrid", [1, 2, 3])
def test_binary_search_small_grid(ngrid):
    """A grid with at most three intervals needs no bits."""
    assert _binary_search(lambda index: pytest.fail("no bit is needed"), ngrid) == (
        0,
        ngrid,
    )


@pytest.mark.parametrize("precision", [1.0, 0.5])
def test_ground_energy_search(backend, precision):
    """The interval contains the ground energy of a symbolic Hamiltonian."""
    backend.set_seed(3)
    hamiltonian = hamiltonians.TFIM(2, h=2.0, dense=False, backend=backend)
    energies, vectors = backend.eigh(hamiltonian.matrix)
    block, alpha, nauxiliary = block_encoding_circuit(
        hamiltonian, method="lcu", backend=backend
    )

    initial_state = Circuit(2)
    initial_state.add(gates.RY(qubit, 0.25) for qubit in range(2))
    state = initial_state(backend=backend).state()
    overlap = float(backend.abs(backend.sum(backend.conj(vectors[:, 0]) * state)))

    lower, upper = ground_energy_search(
        block,
        alpha,
        nauxiliary,
        initial_state,
        0.9 * overlap,
        precision,
        0.05,
        method="sampling",
        backend=backend,
    )

    assert lower < float(energies[0]) < upper
    assert upper - lower <= 3 * precision + 1e-12


def test_ground_energy_search_errors(backend):
    block, alpha, nauxiliary = block_encoding_circuit(
        backend.matrices.Z / 2, backend=backend
    )
    initial_state = Circuit(1)
    measured = Circuit(1)
    measured.add(gates.M(0))
    arguments = {"gamma": 1.0, "precision": 0.3, "failure_probability": 0.1}

    with pytest.raises(TypeError):
        ground_energy_search(
            block, alpha, nauxiliary, initial_state.queue, **arguments, backend=backend
        )
    with pytest.raises(ValueError):
        ground_energy_search(
            block, alpha, nauxiliary, measured, **arguments, backend=backend
        )
    with pytest.raises(ValueError):
        ground_energy_search(
            block,
            alpha,
            nauxiliary,
            initial_state,
            **arguments,
            method="mlqae",
            backend=backend,
        )
    with pytest.raises(ValueError):
        ground_energy_search(
            block, 0.0, nauxiliary, initial_state, **arguments, backend=backend
        )
    with pytest.raises(ValueError):
        ground_energy_search(
            block, alpha, nauxiliary, Circuit(2), **arguments, backend=backend
        )
    for name, value in (
        ("gamma", 0.0),
        ("gamma", 1.1),
        ("precision", 0.0),
        ("failure_probability", 0.0),
        ("failure_probability", 1.0),
    ):
        with pytest.raises(ValueError):
            ground_energy_search(
                block,
                alpha,
                nauxiliary,
                initial_state,
                **{**arguments, name: value},
                backend=backend,
            )


def test_ground_energy_search_exports():
    """The functions are available from ``qibo.models``."""
    assert models.ground_energy_search is ground_energy_search
    assert models.ground_state_preparation is ground_state_preparation
    assert models.low_energy_state_preparation is low_energy_state_preparation


def test_ground_energy_search_qae(backend):
    """The amplitude estimation locates the ground energy of ``Z / 2`` from its ground
    state."""
    backend.set_seed(5)
    block, alpha, nauxiliary = block_encoding_circuit(
        backend.matrices.Z / 2, backend=backend
    )
    initial_state = Circuit(1)
    initial_state.add(gates.X(0))

    lower, upper = ground_energy_search(
        block, alpha, nauxiliary, initial_state, 1.0, 0.3, 0.05, backend=backend
    )

    assert lower < -0.5 < upper
    assert upper - lower <= 3 * 0.3 + 1e-12


@pytest.mark.parametrize("known_shift", [True, False])
def test_ground_state_preparation(backend, known_shift):
    """Given success, the state is close to the ground state, as in Theorem 6 and Corollary 9
    of Lin and Tong, and success has probability at least ``1 - failure_probability``.
    """
    backend.set_seed(7)
    block, alpha, nauxiliary, initial_state, energies, vectors = _tfim(backend)
    gap = float(energies[1] - energies[0])
    epsilon, failure_probability = 0.05, 0.05
    shift = float(energies[0] + energies[1]) / 2 if known_shift else None

    circuit, nfilter = ground_state_preparation(
        block,
        alpha,
        nauxiliary,
        initial_state,
        0.9 * _overlap(initial_state, vectors[:, 0], backend),
        gap,
        epsilon,
        failure_probability,
        shift=shift,
        method="sampling",
        backend=backend,
    )
    state, success = _postselect(circuit, nfilter, backend)

    assert nfilter == nauxiliary + 3
    assert float(backend.abs(backend.sum(backend.conj(vectors[:, 0]) * state))) >= (
        1 - epsilon
    )
    # the search takes half of the failure probability if the shift is not known
    assert success >= 1 - failure_probability / (1 if known_shift else 2)


def test_ground_state_preparation_errors(backend):
    block, alpha, nauxiliary = block_encoding_circuit(
        backend.matrices.Z / 2, backend=backend
    )
    initial_state = Circuit(1)
    arguments = {
        "gamma": 0.7,
        "gap": 1.0,
        "epsilon": 0.1,
        "failure_probability": 0.1,
        "shift": 0.0,
    }

    for name, value in (
        ("gap", 0.0),
        ("gap", 2.5),
        ("epsilon", 0.0),
        ("epsilon", 1.0),
        ("failure_probability", 0.0),
        ("failure_probability", 1.0),
        ("shift", 1.5),
        ("gamma", 0.0),
        ("gamma", 1.1),
    ):
        with pytest.raises(ValueError):
            ground_state_preparation(
                block,
                alpha,
                nauxiliary,
                initial_state,
                **{**arguments, name: value},
                backend=backend,
            )
    with pytest.raises(ValueError):
        ground_state_preparation(
            block, 0.0, nauxiliary, initial_state, **arguments, backend=backend
        )
    with pytest.raises(ValueError):
        ground_state_preparation(
            block, alpha, nauxiliary, Circuit(2), **arguments, backend=backend
        )
    with pytest.raises(TypeError):
        ground_state_preparation(
            block, alpha, nauxiliary, initial_state.queue, **arguments, backend=backend
        )


def test_low_energy_state_preparation(backend):
    """Given success, the energy is below the bound, as in Sec. 6 of Lin and Tong, and
    success has probability at least ``1 - failure_probability``."""
    block, alpha, nauxiliary, initial_state, energies, vectors = _tfim(backend)
    delta, failure_probability = 0.3, 0.05
    energy = float(energies[0]) + 3 * delta
    # only the ground state has energy at most energy - 3 delta
    gamma = 0.95 * _overlap(initial_state, vectors[:, 0], backend)

    circuit, nfilter = low_energy_state_preparation(
        block,
        alpha,
        nauxiliary,
        initial_state,
        gamma,
        energy,
        delta,
        failure_probability,
        backend=backend,
    )
    state, success = _postselect(circuit, nfilter, backend)
    matrix = backend.cast(_tfim_hamiltonian(backend).matrix)

    assert float(backend.real(backend.sum(backend.conj(state) * (matrix @ state)))) <= (
        energy
    )
    assert success >= 1 - failure_probability


def test_low_energy_state_preparation_errors(backend):
    block, alpha, nauxiliary = block_encoding_circuit(
        backend.matrices.Z / 2, backend=backend
    )
    initial_state = Circuit(1)
    arguments = {
        "gamma": 0.7,
        "energy": -0.2,
        "delta": 0.1,
        "failure_probability": 0.1,
    }

    for overrides in (
        {"delta": 0.0},
        # the window of the projector at energy - 2 delta = 0 is wider than alpha = 1
        {"energy": 2.0, "delta": 1.0},
        {"failure_probability": 0.0},
        {"failure_probability": 1.0},
        {"gamma": 0.0},
    ):
        with pytest.raises(ValueError):
            low_energy_state_preparation(
                block,
                alpha,
                nauxiliary,
                initial_state,
                **{**arguments, **overrides},
                backend=backend,
            )
    with pytest.raises(ValueError):
        low_energy_state_preparation(
            block, 0.0, nauxiliary, initial_state, **arguments, backend=backend
        )


def _overlap(initial_state, vector, backend):
    state = initial_state(backend=backend).state()
    return float(backend.abs(backend.sum(backend.conj(vector) * state)))


def _postselect(circuit, nfilter, backend):
    # auxiliary qubits of the projector first, system qubits, and the qubit of FPQAA last
    nsystem = circuit.nqubits - nfilter - 1
    state = circuit(backend=backend).state()
    state = backend.reshape(state, (2**nfilter, 2**nsystem, 2))[0, :, 0]
    norm = float(backend.vector_norm(state))
    return state / norm, norm**2


def _tfim(backend):
    hamiltonian = _tfim_hamiltonian(backend)
    energies, vectors = backend.eigh(hamiltonian.matrix)
    block, alpha, nauxiliary = block_encoding_circuit(
        hamiltonian, method="lcu", backend=backend
    )
    initial_state = Circuit(2)
    initial_state.add(gates.RY(qubit, 1.0) for qubit in range(2))
    return block, alpha, nauxiliary, initial_state, energies, vectors


def _tfim_hamiltonian(backend):
    return hamiltonians.TFIM(2, h=2.0, dense=False, backend=backend)
