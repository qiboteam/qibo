"""Test channels defined in `qibo/gates.py`."""

import numpy as np
import pytest

from qibo import gates, matrices
from qibo.config import PRECISION_TOL
from qibo.quantum_info import (
    partial_trace,
    random_density_matrix,
    random_statevector,
    random_stochastic_matrix,
)


def test_general_channel(backend):
    a_1 = backend.cast(np.sqrt(0.4) * matrices.X)
    a_2 = backend.cast(
        np.sqrt(0.6)
        * np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    )
    initial_state = random_density_matrix(2**2, backend=backend)
    m_1 = backend.kron(backend.identity(2), a_1)
    m_1 = backend.cast(m_1, dtype=m_1.dtype)
    m_2 = backend.cast(a_2, dtype=a_2.dtype)
    target_state = backend.matmul(
        backend.matmul(m_1, initial_state),
        backend.dagger(m_1),
    )
    target_state = target_state + backend.matmul(
        backend.matmul(m_2, initial_state),
        backend.dagger(m_2),
    )

    channel1 = gates.KrausChannel([(1,), (0, 1)], [a_1, a_2])
    assert channel1.target_qubits == (0, 1)
    final_state = backend.apply_channel(channel1, backend.copy(initial_state), 2)
    backend.assert_allclose(final_state, target_state)

    a_1 = gates.Unitary(a_1, 1)
    a_2 = gates.Unitary(a_2, 0, 1)
    channel2 = gates.KrausChannel([(1,), (0, 1)], [a_1, a_2])
    assert channel2.target_qubits == (0, 1)
    final_state = backend.apply_channel(channel2, backend.copy(initial_state), 2)
    backend.assert_allclose(final_state, target_state)

    with pytest.raises(NotImplementedError):
        state = random_statevector(2**2, backend=backend)
        channel1.apply(backend, state, 2)
    with pytest.raises(NotImplementedError):
        channel1.matrix(backend)


def test_controlled_by_channel_error():
    with pytest.raises(ValueError):
        gates.PauliNoiseChannel(0, [("X", 0.5)]).controlled_by(1)

    a_1 = np.sqrt(0.4) * matrices.X
    a_2 = np.sqrt(0.6) * np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
    )
    config = ([(1,), (0, 1)], [a_1, a_2])
    with pytest.raises(ValueError):
        gates.KrausChannel(*config).controlled_by(1)


@pytest.mark.parametrize("pauli_order", ["IXYZ", "IZXY"])
def test_kraus_channel(backend, pauli_order):
    a_1 = np.sqrt(0.4) * matrices.X
    a_2 = np.sqrt(0.6) * matrices.Z

    with pytest.raises(TypeError):
        gates.KrausChannel("0", [a_1])
    with pytest.raises(TypeError):
        gates.KrausChannel([0, 1], [a_1, a_2])
    with pytest.raises(ValueError):
        gates.KrausChannel((0, 1), [a_1])

    test_superop = np.array(
        [
            [0.6 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.4 + 0.0j],
            [0.0 + 0.0j, -0.6 + 0.0j, 0.4 + 0.0j, 0.0 + 0.0j],
            [0.0 + 0.0j, 0.4 + 0.0j, -0.6 + 0.0j, 0.0 + 0.0j],
            [0.4 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.6 + 0.0j],
        ]
    )
    test_choi = backend.cast(
        np.reshape(test_superop, [2] * 4).swapaxes(0, 3).reshape([4, 4])
    )

    pauli_elements = {"I": 2.0, "X": -0.4, "Y": -2.0, "Z": 0.4}
    test_pauli = backend.cast(np.diag([pauli_elements[p] for p in pauli_order]))

    test_superop = backend.cast(test_superop, dtype=test_superop.dtype)
    test_choi = backend.cast(test_choi, dtype=test_choi.dtype)
    test_pauli = backend.cast(test_pauli, dtype=test_pauli.dtype)

    channel = gates.KrausChannel(0, [a_1, a_2])

    backend.assert_allclose(
        channel.to_liouville(backend=backend), test_superop, atol=PRECISION_TOL
    )
    backend.assert_allclose(
        float(
            backend.matrix_norm(channel.to_choi(backend=backend) - test_choi, order=2)
        )
        < PRECISION_TOL,
        True,
    )
    backend.assert_allclose(
        float(
            backend.vector_norm(
                channel.to_pauli_liouville(pauli_order=pauli_order, backend=backend)
                - test_pauli
            )
        )
        < PRECISION_TOL,
        True,
    )


def test_unitary_channel(backend):
    a_1 = backend.matrices.X
    a_2 = backend.matrices.CNOT

    qubits = [(0,), (2, 3)]
    probabilities = [0.4, 0.3]
    matrices_ = list(zip(probabilities, [a_1, a_2]))

    channel = gates.UnitaryChannel(qubits, matrices_)
    initial_state = random_density_matrix(2**4, backend=backend)
    final_state = backend.apply_channel(channel, backend.copy(initial_state), 4)

    eye = backend.identity(2)
    ma_1 = backend.kron(backend.kron(a_1, eye), backend.kron(eye, eye))
    ma_2 = backend.kron(backend.kron(eye, eye), a_2)
    ma_1 = backend.cast(ma_1, dtype=ma_1.dtype)
    ma_2 = backend.cast(ma_2, dtype=ma_2.dtype)
    target_state = (
        0.3 * initial_state
        + 0.4 * backend.matmul(ma_1, backend.matmul(initial_state, ma_1))
        + 0.3 * backend.matmul(ma_2, backend.matmul(initial_state, ma_2))
    )
    backend.assert_allclose(final_state, target_state)


def test_unitary_channel_probability_tolerance(backend):
    """Create ``UnitaryChannel`` with probability sum within tolerance (see #562)."""
    nqubits = 2
    param = 0.006
    num_terms = 2 ** (2 * nqubits)
    max_param = num_terms / (num_terms - 1)
    prob_identity = 1 - param / max_param
    prob_pauli = param / num_terms
    qubits = (0, 1)
    probs = [prob_identity] + [prob_pauli] * (num_terms - 1)
    probs = np.array(probs, dtype="float64")
    matrices_ = [(p, np.random.random((4, 4))) for p in probs]
    gates.UnitaryChannel(qubits, matrices_)

    probs = np.zeros_like(probs)
    matrices_ = [(p, np.random.random((4, 4))) for p in probs]
    identity_channel = gates.UnitaryChannel(qubits, matrices_)
    backend.assert_allclose(
        identity_channel.to_liouville(backend=backend), backend.identity(num_terms)
    )


def test_unitary_channel_errors():
    """Check errors raised by ``gates.UnitaryChannel``."""
    a_1 = matrices.X
    a_2 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])

    qubits = [(0,), (2, 3)]
    # Invalid ops
    with pytest.raises(TypeError):
        gates.UnitaryChannel(qubits, [a_1, (0.1, a_2)])
    # Invalid qubit length
    with pytest.raises(ValueError):
        gates.UnitaryChannel(qubits + [(0,)], [(0.4, a_1), (0.3, a_2)])
    # Probability > 1
    with pytest.raises(ValueError):
        gates.UnitaryChannel(qubits, [(0.4, a_1), (1.1, a_2)])
    # Probability sum > 1
    with pytest.raises(ValueError):
        gates.UnitaryChannel(qubits, [(0.5, a_1), (0.6, a_2)])


@pytest.mark.parametrize("pauli_order", ["IXYZ", "IZXY"])
def test_pauli_noise_channel(backend, pauli_order):
    initial_state = random_density_matrix(2**2, backend=backend)
    qubits = (1,)
    channel = gates.PauliNoiseChannel(qubits, [("X", 0.3)])
    final_state = backend.apply_channel(channel, backend.copy(initial_state), 2)
    gate = gates.X(1)
    target_state = backend.apply_gate(gate, backend.copy(initial_state), 2)
    target_state = 0.3 * target_state + 0.7 * initial_state
    backend.assert_allclose(final_state, target_state)

    basis = ["X", "Y", "Z"]
    pnp = np.array([0.1, 0.02, 0.05])
    noise_elements = {
        "I": 1,
        "X": 1 - 2 * pnp[1] - 2 * pnp[2],
        "Y": 1 - 2 * pnp[0] - 2 * pnp[2],
        "Z": 1 - 2 * pnp[0] - 2 * pnp[1],
    }
    test_representation = np.diag([noise_elements[p] for p in pauli_order])

    liouville = gates.PauliNoiseChannel(0, list(zip(basis, pnp))).to_pauli_liouville(
        normalize=True, pauli_order=pauli_order, backend=backend
    )
    norm = float(
        backend.matrix_norm(backend.to_numpy(liouville) - test_representation, order=2)
    )

    assert norm < PRECISION_TOL


def test_depolarizing_channel_errors():
    with pytest.raises(ValueError):
        gates.DepolarizingChannel(0, 1.5)
    with pytest.raises(ValueError):
        gates.DepolarizingChannel([0, 1], 0.1).to_choi(nqubits=1)


def test_depolarizing_channel(backend):
    lam = 0.3
    initial_state = random_density_matrix(2**3, backend=backend)
    initial_state_r = partial_trace(initial_state, (2,), backend=backend)
    channel = gates.DepolarizingChannel((0, 1), lam)
    final_state = channel.apply(backend, backend.copy(initial_state), 3)
    final_state_r = partial_trace(final_state, (2,), backend=backend)
    target_state_r = (1 - lam) * initial_state_r + lam * backend.cast(
        np.identity(4)
    ) / 4
    backend.assert_allclose(final_state_r, target_state_r)


def test_amplitude_damping_channel(backend):
    with pytest.raises(TypeError):
        gates.AmplitudeDampingChannel(0, "0.1")
    with pytest.raises(ValueError):
        gates.AmplitudeDampingChannel(0, 1.1)

    gamma = np.random.rand()
    kraus_0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    kraus_1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    kraus_0 = backend.cast(kraus_0, dtype=kraus_0.dtype)
    kraus_1 = backend.cast(kraus_1, dtype=kraus_1.dtype)

    channel = gates.AmplitudeDampingChannel(0, gamma)

    initial_state = random_density_matrix(2**1, backend=backend)
    final_state = channel.apply(backend, backend.copy(initial_state), 1)
    target_state = kraus_0 @ initial_state @ backend.dagger(
        kraus_0
    ) + kraus_1 @ initial_state @ backend.dagger(kraus_1)

    backend.assert_allclose(final_state, target_state)


def test_phase_damping_channel(backend):
    with pytest.raises(TypeError):
        gates.PhaseDampingChannel(0, "0.1")
    with pytest.raises(ValueError):
        gates.PhaseDampingChannel(0, 1.1)

    gamma = np.random.rand()
    kraus_0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    kraus_1 = np.array([[0, 0], [0, np.sqrt(gamma)]], dtype=complex)
    kraus_0 = backend.cast(kraus_0, dtype=kraus_0.dtype)
    kraus_1 = backend.cast(kraus_1, dtype=kraus_1.dtype)

    channel = gates.PhaseDampingChannel(0, gamma)

    initial_state = random_density_matrix(2**1, backend=backend)
    final_state = channel.apply(backend, backend.copy(initial_state), 1)
    target_state = kraus_0 @ initial_state @ backend.transpose(
        backend.conj(kraus_0), (1, 0)
    ) + kraus_1 @ initial_state @ backend.dagger(kraus_1)

    backend.assert_allclose(final_state, target_state)


@pytest.mark.parametrize(
    "t_1,t_2,time,excpop", [(0.8, 0.5, 1.0, 0.4), (0.5, 0.8, 1.0, 0.4)]
)
def test_thermal_relaxation_channel(backend, t_1, t_2, time, excpop):
    """Check ``gates.ThermalRelaxationChannel`` on a 3-qubit random density matrix."""
    initial_state = random_density_matrix(2**3, backend=backend)
    gate = gates.ThermalRelaxationChannel(0, [t_1, t_2, time, excpop])
    final_state = gate.apply(backend, backend.copy(initial_state), 3)

    if t_2 > t_1:
        p_0, p_1, exp = (
            gate.init_kwargs["p_0"],
            gate.init_kwargs["p_1"],
            gate.init_kwargs["e_t2"],
        )
        matrix = backend.diag([1 - p_1, p_1, p_0, 1 - p_0])
        matrix[0, -1], matrix[-1, 0] = exp, exp
        matrix = backend.reshape(matrix, 4 * (2,))
        # Apply matrix using Eq. (3.28) from arXiv:1111.6950
        target_state = backend.reshape(backend.copy(initial_state), 6 * (2,))
        target_state = backend.einsum(
            "abcd,aJKcjk->bJKdjk", matrix, backend.to_numpy(target_state)
        )
        target_state = backend.reshape(target_state, initial_state.shape)
    else:
        p_0, p_1, p_z = (
            gate.init_kwargs["p_0"],
            gate.init_kwargs["p_1"],
            gate.init_kwargs["p_z"],
        )
        m_z = backend.kron(
            backend.matrices.Z,
            backend.kron(backend.matrices.I(2), backend.matrices.I(2)),
        )
        z_rho = m_z @ initial_state @ m_z

        trace = partial_trace(initial_state, (0,), backend=backend)
        trace = backend.reshape(trace, 4 * (2,))
        zeros = backend.tensordot(
            trace, backend.cast([[1, 0], [0, 0]], dtype=trace.dtype), axes=0
        )
        ones = backend.tensordot(
            trace, backend.cast([[0, 0], [0, 1]], dtype=trace.dtype), axes=0
        )
        zeros = backend.transpose(zeros, [4, 0, 1, 5, 2, 3])
        ones = backend.transpose(ones, [4, 0, 1, 5, 2, 3])

        target_state = (1 - p_0 - p_1 - p_z) * initial_state + p_z * z_rho
        target_state += backend.reshape(p_0 * zeros + p_1 * ones, initial_state.shape)

    backend.assert_allclose(final_state, target_state)


@pytest.mark.parametrize("excpop", [0.0, 0.4])
@pytest.mark.parametrize("t_1,t_2", [(0.8, 0.5), (0.5, 0.8), (0.5, 1.0)])
def test_thermal_relaxation_channel_kraus(backend, t_1, t_2, excpop):
    """Check that the Kraus operators of ``gates.ThermalRelaxationChannel`` are
    complete and reproduce the action of the channel on a random density matrix."""
    gate = gates.ThermalRelaxationChannel(0, [t_1, t_2, 1.0, excpop])
    operators = [backend.cast(op.matrix(backend)) for op in gate.gates]

    completeness = sum(backend.dagger(op) @ op for op in operators)
    backend.assert_allclose(completeness, backend.identity(2), atol=1e-8)

    initial_state = random_density_matrix(2, backend=backend)
    final_state = gate.apply(backend, backend.copy(initial_state), 1)
    target_state = sum(op @ initial_state @ backend.dagger(op) for op in operators)

    backend.assert_allclose(final_state, target_state, atol=1e-8)


@pytest.mark.parametrize("qubit", [0, 1, 2])
@pytest.mark.parametrize("t_1,t_2", [(0.8, 0.5), (0.5, 0.8)])
def test_thermal_relaxation_channel_target_qubit(backend, t_1, t_2, qubit):
    """Check that ``gates.ThermalRelaxationChannel`` only acts on its target qubit."""
    nqubits = 3
    initial_state = random_density_matrix(2**nqubits, seed=1, backend=backend)
    gate = gates.ThermalRelaxationChannel(qubit, [t_1, t_2, 1.0, 0.4])
    final_state = gate.apply(backend, backend.copy(initial_state), nqubits)

    target_state = 0
    for op in gate.gates:
        operator = backend.kron(
            backend.kron(backend.identity(2**qubit), backend.cast(op.matrix(backend))),
            backend.identity(2 ** (nqubits - qubit - 1)),
        )
        target_state += operator @ initial_state @ backend.dagger(operator)

    backend.assert_allclose(final_state, target_state, atol=1e-8)


@pytest.mark.parametrize(
    "params",
    [
        [0.5],
        [0.5, 0.5, 0.5, 0.5, 0.5],
        [1.0, 0.5, 1.5, 1.5],
        [1.0, 0.5, -0.5, 0.5],
        [1.0, -0.5, 1.5, 0.5],
        [-1.0, 0.5, 1.5, 0.5],
        [1.0, 3.0, 1.5, 0.5],
    ],
)
def test_thermal_relaxation_channel_errors(params):
    with pytest.raises(ValueError):
        gates.ThermalRelaxationChannel(0, params)


def test_readout_error_channel(backend):
    with pytest.raises(ValueError):
        gates.ReadoutErrorChannel(0, np.array([[1.1, 0], [0.5, 0.5]]))

    nqubits = 1
    dim = 2**nqubits

    rho = random_density_matrix(dim, seed=1, backend=backend)
    stochastic_noise = random_stochastic_matrix(dim, seed=1, backend=backend)

    probability_sum = gates.ReadoutErrorChannel(0, stochastic_noise).apply(
        backend, rho, 1
    )
    probability_sum = np.diag(backend.to_numpy(probability_sum)).sum().real

    backend.assert_allclose(probability_sum - 1 < PRECISION_TOL, True)


def test_reset_channel(backend):
    initial_state = random_density_matrix(2**3, backend=backend)
    gate = gates.ResetChannel(0, [0.2, 0.2])
    final_state = backend.reset_error_density_matrix(
        gate, backend.copy(initial_state), 3
    )

    trace = backend.to_numpy(partial_trace(initial_state, (0,), backend=backend))
    trace = np.reshape(trace, 4 * (2,))

    zeros = np.tensordot(trace, np.array([[1, 0], [0, 0]], dtype=trace.dtype), axes=0)
    ones = np.tensordot(trace, np.array([[0, 0], [0, 1]], dtype=trace.dtype), axes=0)
    zeros = np.transpose(zeros, [4, 0, 1, 5, 2, 3])
    ones = np.transpose(ones, [4, 0, 1, 5, 2, 3])
    zeros = backend.cast(zeros, dtype=zeros.dtype)
    ones = backend.cast(ones, dtype=ones.dtype)

    target_state = 0.6 * initial_state + 0.2 * backend.reshape(
        zeros + ones, initial_state.shape
    )

    backend.assert_allclose(final_state, target_state)


@pytest.mark.parametrize("p_0,p_1", [(0, -0.1), (-0.1, 0), (0.5, 0.6), (0.8, 0.3)])
def test_reset_channel_errors(p_0, p_1):
    with pytest.raises(ValueError):
        gates.ResetChannel(0, [p_0])
    with pytest.raises(ValueError):
        gates.ResetChannel(0, [p_0, p_1])


@pytest.mark.parametrize(
    "channel,qubits,new_qubits",
    [
        ("kraus", [(1,), (0, 2)], [(10,), (0, 8)]),
        ("unitary", [(0,), (2, 3)], [(10,), (0, 8)]),
        ("pauli", 0, 3),
        ("damp/depol", 0, 5),
        ("thermal", 0, 2),
        ("readout", (0, 5), (3, 2)),
        ("reset", 10, 3),
    ],
)
def test_on_qubits(backend, channel, qubits, new_qubits):
    if channel == "kraus":
        a_1 = np.sqrt(0.4) * matrices.X
        a_2 = np.sqrt(0.6) * np.kron(matrices.Z, matrices.Z)

        gate = gates.KrausChannel(qubits, [a_1, a_2])
        new_gate = gate.on_qubits({0: 0, 1: 10, 2: 8})

        assert isinstance(new_gate, gates.KrausChannel)
        assert new_gate.target_qubits == tuple(
            sorted([q for row in new_qubits for q in row])
        )

    if channel == "unitary":
        a_1 = matrices.X
        a_2 = matrices.CNOT

        probabilities = [0.4, 0.3]
        matrices_ = list(zip(probabilities, [a_1, a_2]))

        gate = gates.UnitaryChannel(qubits, matrices_)
        new_gate = gate.on_qubits({0: 10, 2: 0, 3: 8})

        assert isinstance(new_gate, gates.UnitaryChannel)
        assert new_gate.target_qubits == tuple(
            sorted([q for row in new_qubits for q in row])
        )

    if channel == "pauli":
        gate = gates.PauliNoiseChannel(qubits, [("X", 0.3)])
        new_gate = gate.on_qubits({qubits: new_qubits})

        assert isinstance(new_gate, gates.PauliNoiseChannel)
        assert new_gate.qubits[0] == new_qubits
        assert new_gate.init_kwargs == {"X": 0.3}

    if channel == "damp/depol":
        for channel_class in (
            gates.DepolarizingChannel,
            gates.AmplitudeDampingChannel,
            gates.PhaseDampingChannel,
        ):
            param_name = (
                "lam" if channel_class == gates.DepolarizingChannel else "gamma"
            )
            param = np.random.rand()
            gate = channel_class(qubits, param)
            new_gate = gate.on_qubits({qubits: new_qubits})

            assert isinstance(new_gate, channel_class)
            assert new_gate.qubits[0] == new_qubits
            assert new_gate.init_kwargs[param_name] == param

    if channel == "thermal":
        parameters = [0.8, 0.5, 1.0, 0.4]
        gate = gates.ThermalRelaxationChannel(qubits, parameters)
        new_gate = gate.on_qubits({qubits: new_qubits})

        assert isinstance(new_gate, gates.ThermalRelaxationChannel)
        assert new_gate.init_args[0] == new_qubits
        assert (
            new_gate.init_args[1:] + [new_gate.init_kwargs["excited_population"]]
            == parameters
        )

    if channel == "readout":
        probabilities = random_stochastic_matrix(
            2 ** len(qubits), seed=10, backend=backend
        )
        gate = gates.ReadoutErrorChannel(qubits, probabilities)
        new_gate = gate.on_qubits(dict(zip(qubits, new_qubits)))

        assert isinstance(new_gate, gates.ReadoutErrorChannel)
        assert new_gate.target_qubits == tuple(sorted(new_qubits))

    if channel == "reset":
        probabilities = [0.2, 0.2]
        gate = gates.ResetChannel(qubits, probabilities)
        new_gate = gate.on_qubits({qubits: new_qubits})

        assert isinstance(new_gate, gates.ResetChannel)
        assert new_gate.qubits[0] == new_qubits
        assert [
            new_gate.init_kwargs["p_0"],
            new_gate.init_kwargs["p_1"],
        ] == probabilities
