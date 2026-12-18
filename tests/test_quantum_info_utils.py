import math
from collections import Counter
from functools import reduce
from re import finditer

import numpy as np
import pytest

from qibo import Circuit, gates, matrices
from qibo.backends import NumpyBackend
from qibo.config import PRECISION_TOL
from qibo.models import QPE
from qibo.quantum_info.metrics import fidelity
from qibo.quantum_info.random_ensembles import random_clifford
from qibo.quantum_info.utils import (
    bitstring_to_phase,
    decompose_permutation,
    estimate_binary_amplitude,
    estimate_phase,
    haar_integral,
    hadamard_transform,
    hamming_distance,
    hamming_weight,
    hellinger_distance,
    hellinger_fidelity,
    hellinger_shot_error,
    pqc_integral,
    total_variation_distance,
)


@pytest.mark.parametrize("nbits", [1, 3, 5])
@pytest.mark.parametrize(
    "kind",
    [
        str,
        list,
        tuple,
        lambda b: np.array(list(b)),
        lambda b: list(map(int, b)),
        lambda b: tuple(map(int, b)),
        lambda b: np.array(list(map(int, b))),
    ],
)
def test_bitstring_to_phase(nbits, kind):
    for value in range(2**nbits):
        bitstring = f"{value:0{nbits}b}"
        # binary fraction 0.b_1 b_2 ... b_t, with b_1 being the most significant bit
        target = sum(int(bit) * 2 ** (-j) for j, bit in enumerate(bitstring, start=1))
        phase = bitstring_to_phase(kind(bitstring))
        assert isinstance(phase, float)
        assert 0 <= phase < 1
        assert phase == target == value / 2**nbits


def test_bitstring_to_phase_leading_zeros_and_large_bitstrings():
    assert bitstring_to_phase("1") == 0.5
    assert bitstring_to_phase("01") == 0.25
    assert bitstring_to_phase("001") == 0.125
    assert bitstring_to_phase("0" * 64) == 0.0
    assert bitstring_to_phase("1" * 53) == 1 - 2**-53


@pytest.mark.parametrize("bitstring", [5, True, 0, np.int64(5), np.uint8(3)])
def test_bitstring_to_phase_int_error(bitstring):
    with pytest.raises(TypeError, match="leading zeros are lost"):
        bitstring_to_phase(bitstring)


@pytest.mark.parametrize("bitstring", [0.5, None, 1j, np.float64(0.5), np.array(1)])
def test_bitstring_to_phase_non_iterable_error(bitstring):
    # the message is the one of the function, not the one of the iteration of the object
    with pytest.raises(
        TypeError, match="must be a str, list or tuple of bits"
    ) as error:
        bitstring_to_phase(bitstring)
    assert "leading zeros" not in str(error.value)
    assert "not iterable" not in str(error.value)


@pytest.mark.parametrize(
    "bitstring", ["", [], (), "012", "01a", [0, 2], ["01", "1"], [0.0, 1.0], [None]]
)
def test_bitstring_to_phase_value_error(bitstring):
    with pytest.raises(ValueError):
        bitstring_to_phase(bitstring)


@pytest.mark.parametrize("method", ["qae", "sampling"])
def test_estimate_binary_amplitude_array(backend, method):
    """Arrays of probabilities are read as the mapping from their indices in binary."""
    probabilities = backend.cast([0.1, 0.2, 0.3, 0.1, 0.1, 0.1, 0.05, 0.05])
    mapping = {format(index, "03b"): float(probabilities[index]) for index in range(8)}

    assert estimate_binary_amplitude(
        probabilities, 0.4, 0.6, method=method
    ) == estimate_binary_amplitude(mapping, 0.4, 0.6, method=method)


def test_estimate_binary_amplitude_errors(backend):
    with pytest.raises(ValueError):
        estimate_binary_amplitude({"0": 1}, 0.2, 0.4, method="mlqae")
    for gamma0, gamma1 in ((0.4, 0.4), (-0.1, 0.4), (0.2, 1.1)):
        with pytest.raises(ValueError):
            estimate_binary_amplitude({"0": 1}, gamma0, gamma1)
    with pytest.raises(TypeError):
        estimate_binary_amplitude([0.5, 0.5], 0.2, 0.4)
    for shape in ((3,), (1,), (2, 2)):
        with pytest.raises(ValueError):
            estimate_binary_amplitude(backend.zeros(shape), 0.2, 0.4)
    with pytest.raises(ValueError):
        estimate_binary_amplitude({}, 0.2, 0.4)
    with pytest.raises(ValueError):
        estimate_binary_amplitude({"0": 1, "01": 1}, 0.2, 0.4)
    with pytest.raises(ValueError):
        estimate_binary_amplitude({"0": 0, "1": 0}, 0.2, 0.4)


@pytest.mark.parametrize(
    "outcomes, expected",
    [
        # phases 1/8 and 3/8 give |sin(pi phase)| of 0.38 and 0.92, against 0.5
        ({"001": 3, "011": 2}, 0),
        ({"001": 2, "011": 3}, 1),
        # a tie is not a majority
        ({"001": 1, "011": 1}, 0),
        # the phases phi and 1 - phi give the same amplitude
        (Counter({"101": 4, "001": 1}), 1),
    ],
)
def test_estimate_binary_amplitude_qae(outcomes, expected):
    assert estimate_binary_amplitude(outcomes, 0.4, 0.6) == expected


def test_estimate_binary_amplitude_result(backend):
    """The result of an execution is read through its frequencies."""
    backend.set_seed(7)
    # amplitude cos(1 / 2) = 0.88 of |0>, against the thresholds 0.5 and 0.7
    circuit = Circuit(1)
    circuit.add(gates.RY(0, theta=1.0))
    circuit.add(gates.M(0))
    result = backend.execute_circuit(circuit, nshots=101)

    assert estimate_binary_amplitude(result, 0.5, 0.7, method="sampling") == 1


@pytest.mark.parametrize(
    "outcomes, expected",
    [
        # threshold (0.3^2 + 0.5^2) / 2 = 0.17 on the frequency of "00"
        ({"00": 1, "01": 4, "11": 5}, 0),
        ({"00": 2, "01": 3, "11": 5}, 1),
        ({"01": 7, "10": 3}, 0),
    ],
)
def test_estimate_binary_amplitude_sampling(outcomes, expected):
    output = estimate_binary_amplitude(outcomes, 0.3, 0.5, method="sampling")
    assert output == expected


@pytest.mark.parametrize(
    "frequencies, phase",
    [
        (Counter({"0101": 90, "0100": 6, "0110": 4}), 5 / 16),
        ({"00": 0.1, "01": 0.2, "10": 0.6, "11": 0.1}, 0.5),
        ({"1": 1}, 0.5),
        # the first of the most probable outcomes is used
        ({"01": 5, "10": 5}, 0.25),
        ({"10": 5, "01": 5}, 0.5),
    ],
)
def test_estimate_phase_mapping(frequencies, phase):
    assert estimate_phase(frequencies) == phase


@pytest.mark.parametrize(
    "probabilities, phase",
    [
        ([0.05, 0.1, 0.6, 0.25], 0.5),
        ([0.7, 0.1, 0.1, 0.1], 0.0),
        ([0.0, 0.1, 0.1, 0.8, 0.0, 0.0, 0.0, 0.0], 3 / 8),
        ([0.5, 0.5], 0.0),
    ],
)
def test_estimate_phase_array(backend, probabilities, phase):
    assert estimate_phase(backend.cast(probabilities)) == phase


@pytest.mark.parametrize("nqubits_counting", [3, 4])
@pytest.mark.parametrize("numerator", [1, 5])
def test_estimate_phase_result(backend, nqubits_counting, numerator):
    phase = numerator / 2**nqubits_counting
    unitary = Circuit(1)
    unitary.add(gates.U1(0, theta=2 * math.pi * phase))
    qpe = QPE(unitary, nqubits_counting)

    circuit = Circuit(qpe.nqubits)
    circuit.add(gates.X(nqubits_counting))
    circuit.add(qpe)
    result = backend.execute_circuit(circuit, nshots=100)

    assert estimate_phase(result) == phase
    assert estimate_phase(result.frequencies()) == phase


@pytest.mark.parametrize("phase", [0.3, 0.7, 0.9])
def test_estimate_phase_not_representable(backend, phase):
    nqubits_counting = 5
    unitary = Circuit(1)
    unitary.add(gates.U1(0, theta=2 * math.pi * phase))
    qpe = QPE(unitary, nqubits_counting, measure=False)

    circuit = Circuit(qpe.nqubits)
    circuit.add(gates.X(nqubits_counting))
    circuit.add(qpe)
    result = backend.execute_circuit(circuit)
    probabilities = result.probabilities(qubits=list(range(nqubits_counting)))

    # the most probable outcome is the closest value to the phase that is representable
    estimate = estimate_phase(probabilities)
    assert estimate == round(phase * 2**nqubits_counting) / 2**nqubits_counting
    assert abs(estimate - phase) <= 2 ** (-nqubits_counting - 1)


def test_estimate_phase_errors(backend):
    with pytest.raises(ValueError):
        estimate_phase({})
    with pytest.raises(ValueError):
        estimate_phase(Counter())
    # bitstrings with different lengths
    with pytest.raises(ValueError):
        estimate_phase({"01": 3, "0": 1})
    # keys that are not bitstrings
    with pytest.raises(ValueError):
        estimate_phase({"02": 3})
    # keys that are not bitstrings raise the error of the conversion into a phase, instead of
    # an error about the length of the keys
    for keys in ({5: 3}, {5: 3, 2: 1}, {None: 1}):
        with pytest.raises(TypeError, match="must be a str, list or tuple of bits"):
            estimate_phase(keys)

    for invalid in ("0101", 0.5, [0.1, 0.9], None):
        with pytest.raises(TypeError):
            estimate_phase(invalid)

    # arrays that are not one-dimensional or do not have 2^t elements, with t > 0
    for probabilities in ([[0.5, 0.5]], [0.2, 0.3, 0.5], [1.0], 0.5):
        with pytest.raises(ValueError):
            estimate_phase(backend.cast(probabilities))


@pytest.mark.parametrize("bitstring", range(2**5))
@pytest.mark.parametrize(
    "kind",
    [
        str,
        list,
        tuple,
        lambda b: np.array(list(b)),
        lambda b: int(b, 2),
        lambda b: list(map(int, b)),
    ],
)
def test_hamming_weight(bitstring, kind):
    with pytest.raises(TypeError):
        hamming_weight("0101", return_indexes="True")
    with pytest.raises(TypeError):
        hamming_weight(2.3)

    bitstring = f"{bitstring:b}"
    weight_test = len(bitstring.replace("0", ""))
    indexes_test = [item.start() for item in finditer("1", bitstring)]

    weight = hamming_weight(kind(bitstring), False)
    indexes = hamming_weight(kind(bitstring), True)

    assert weight == weight_test
    assert indexes == indexes_test


bitstring_1, bitstring_2 = "11111", "10101"


@pytest.mark.parametrize(
    ["bitstring_1", "bitstring_2"],
    [
        [bitstring_1, bitstring_2],
        [int(bitstring_1, 2), int(bitstring_2, 2)],
        [list(bitstring_1), list(bitstring_2)],
        [tuple(bitstring_1), tuple(bitstring_2)],
    ],
)
def test_hamming_distance(bitstring_1, bitstring_2):
    with pytest.raises(TypeError):
        hamming_distance("0101", "1010", return_indexes="True")
    with pytest.raises(TypeError):
        hamming_distance(2.3, "1010")
    with pytest.raises(TypeError):
        hamming_distance("1010", 2.3)

    distance = hamming_distance(bitstring_1, bitstring_2)
    indexes = hamming_distance(bitstring_1, bitstring_2, return_indexes=True)

    assert distance == 2
    assert indexes == [1, 3]


@pytest.mark.parametrize("is_matrix", [False, True])
@pytest.mark.parametrize("implementation", ["fast", "regular"])
@pytest.mark.parametrize("nqubits", [3, 4, 5])
def test_hadamard_transform(backend, nqubits, implementation, is_matrix):
    with pytest.raises(TypeError):
        test = np.random.rand(2, 2, 2)
        test = backend.cast(test, dtype=test.dtype)
        test = hadamard_transform(test, implementation=implementation, backend=backend)
    with pytest.raises(TypeError):
        test = np.random.rand(2, 3)
        test = backend.cast(test, dtype=test.dtype)
        test = hadamard_transform(test, implementation=implementation, backend=backend)
    with pytest.raises(TypeError):
        test = np.random.rand(3, 3)
        test = backend.cast(test, dtype=test.dtype)
        test = hadamard_transform(test, implementation=implementation, backend=backend)
    with pytest.raises(TypeError):
        test = np.random.rand(2**nqubits)
        test = backend.cast(test, dtype=test.dtype)
        test = hadamard_transform(test, implementation=True, backend=backend)
    with pytest.raises(ValueError):
        test = np.random.rand(2**nqubits)
        test = backend.cast(test, dtype=test.dtype)
        test = hadamard_transform(test, implementation="fas", backend=backend)

    dim = 2**nqubits

    state = np.random.rand(dim, dim) if is_matrix else np.random.rand(dim)
    state = backend.cast(state, dtype=state.dtype)

    hadamards = np.real(reduce(np.kron, [matrices.H] * nqubits))
    hadamards /= 2 ** (nqubits / 2)
    hadamards = backend.cast(hadamards, dtype=hadamards.dtype)

    test_transformed = hadamards @ state
    if is_matrix:
        test_transformed = test_transformed @ hadamards

    transformed = hadamard_transform(
        state, implementation=implementation, backend=backend
    )

    backend.assert_allclose(transformed, test_transformed, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("kind", [None, list])
@pytest.mark.parametrize("validate", [False, True])
def test_hellinger(backend, validate, kind):
    with pytest.raises(TypeError):
        prob = backend.random_sample((1, 2))
        prob_q = backend.random_sample((1, 5))
        hellinger_distance(prob, prob_q, backend=backend)
    with pytest.raises(TypeError):
        prob = backend.random_sample((1, 2))[0]
        prob_q = np.array([])
        prob_q = backend.cast(prob_q, dtype=prob_q.dtype)
        hellinger_distance(prob, prob_q, backend=backend)
    with pytest.raises(ValueError):
        prob = backend.cast([-1, 2.0], dtype=backend.float64)
        prob_q = backend.random_sample((1, 2))[0]
        hellinger_distance(prob, prob_q, validate=True, backend=backend)
    with pytest.raises(ValueError):
        prob = backend.random_sample((1, 2))[0]
        prob_q = backend.cast([1.0, 0.0], dtype=backend.float64)
        hellinger_distance(prob, prob_q, validate=True, backend=backend)
    with pytest.raises(ValueError):
        prob = backend.cast([1.0, 0.0], dtype=backend.float64)
        prob_q = backend.random_sample((1, 2))[0]
        hellinger_distance(prob, prob_q, validate=True, backend=backend)

    prob_p = backend.random_sample(10)
    prob_q = backend.random_sample(10)
    prob_p /= backend.sum(prob_p)
    prob_q /= backend.sum(prob_q)

    target = float(
        backend.vector_norm(backend.sqrt(prob_p) - backend.sqrt(prob_q)) / np.sqrt(2)
    )

    prob_p = (
        kind(prob_p) if kind is not None else backend.cast(prob_p, dtype=prob_p.dtype)
    )
    prob_q = (
        kind(prob_q) if kind is not None else backend.cast(prob_q, dtype=prob_q.dtype)
    )

    distance = hellinger_distance(prob_p, prob_q, validate=validate, backend=backend)
    fidelity = hellinger_fidelity(prob_p, prob_q, validate=validate, backend=backend)

    backend.assert_allclose(distance, target)
    backend.assert_allclose(fidelity, (1 - target**2) ** 2)


@pytest.mark.parametrize("kind", [None, list])
@pytest.mark.parametrize("validate", [False, True])
def test_hellinger_shot_error(backend, validate, kind):
    nqubits, nshots = 5, 1000

    if backend.platform in ("cupy", "cuquantum"):
        circuit = random_clifford(nqubits, seed=1, backend=NumpyBackend())
        circuit_2 = random_clifford(nqubits, seed=2, backend=NumpyBackend())
    else:
        circuit = random_clifford(nqubits, seed=1, backend=backend)
        circuit_2 = random_clifford(nqubits, seed=2, backend=backend)

    circuit.add(gates.M(qubit) for qubit in range(nqubits))
    circuit_2.add(gates.M(qubit) for qubit in range(nqubits))

    prob_dist_p = backend.execute_circuit(circuit, nshots=nshots).probabilities()
    prob_dist_q = backend.execute_circuit(circuit_2, nshots=nshots).probabilities()

    if kind is not None:
        prob_dist_p = kind(prob_dist_p)
        prob_dist_q = kind(prob_dist_q)

    hellinger_error = hellinger_shot_error(
        prob_dist_p, prob_dist_q, nshots, validate=validate, backend=backend
    )
    hellinger_fid = hellinger_fidelity(
        prob_dist_p, prob_dist_q, validate=validate, backend=backend
    )

    assert 1.5 * hellinger_error < hellinger_fid


@pytest.mark.parametrize("kind", [None, list])
@pytest.mark.parametrize("validate", [False, True])
def test_total_variation_distance(backend, validate, kind):
    with pytest.raises(ValueError):
        prob = backend.cast([-1, 2.0], dtype=backend.float64)
        prob_q = backend.random_sample((1, 2))[0]
        total_variation_distance(prob, prob_q, validate=True, backend=backend)
    with pytest.raises(ValueError):
        prob = backend.random_sample((1, 2))[0]
        prob_q = backend.cast([1.0, 0.0], dtype=backend.float64)
        total_variation_distance(prob, prob_q, validate=True, backend=backend)
    with pytest.raises(ValueError):
        prob = backend.cast([1.0, 0.0], dtype=backend.float64)
        prob_q = backend.random_sample((1, 2))[0]
        total_variation_distance(prob, prob_q, validate=True, backend=backend)

    prob_p = backend.random_sample(10)
    prob_q = backend.random_sample(10)
    prob_p /= backend.sum(prob_p)
    prob_q /= backend.sum(prob_q)

    target = float(backend.vector_norm(prob_p - prob_q, order=1) / 2)

    prob_p = (
        kind(prob_p) if kind is not None else backend.cast(prob_p, dtype=prob_p.dtype)
    )
    prob_q = (
        kind(prob_q) if kind is not None else backend.cast(prob_q, dtype=prob_q.dtype)
    )

    tvd = total_variation_distance(prob_p, prob_q, validate, backend)
    distance = hellinger_distance(prob_p, prob_q, validate, backend)

    backend.assert_allclose(tvd, target)
    assert tvd <= np.sqrt(2) * distance
    assert tvd >= distance**2


def test_haar_integral_errors(backend):
    with pytest.raises(TypeError):
        nqubits, power_t, samples = 0.5, 2, 10
        haar_integral(nqubits, power_t, samples, backend=backend)
    with pytest.raises(TypeError):
        nqubits, power_t, samples = 2, 0.5, 10
        haar_integral(nqubits, power_t, samples, backend=backend)
    with pytest.raises(TypeError):
        nqubits, power_t, samples = 2, 1, 1.2
        haar_integral(nqubits, power_t, samples=samples, backend=backend)


@pytest.mark.parametrize("power_t", [1, 2])
@pytest.mark.parametrize("nqubits", [2, 3])
def test_haar_integral(backend, nqubits, power_t):
    samples = int(1e4)

    haar_int_exact = haar_integral(nqubits, power_t, samples=None, backend=backend)

    haar_int_sampled = haar_integral(nqubits, power_t, samples=samples, backend=backend)

    backend.assert_allclose(haar_int_sampled, haar_int_exact, atol=1e-1)


def test_pqc_integral(backend):
    with pytest.raises(TypeError):
        power_t, samples = 0.5, 10
        circuit = Circuit(2)
        pqc_integral(circuit, power_t, samples, backend=backend)
    with pytest.raises(TypeError):
        power_t, samples = 2, 0.5
        circuit = Circuit(2)
        pqc_integral(circuit, power_t, samples, backend=backend)

    circuit = Circuit(2)
    power_t, samples = 1, 100

    pqc_int = pqc_integral(circuit, power_t, samples, backend=backend)

    fid = fidelity(pqc_int, pqc_int, backend=backend)

    backend.assert_allclose(fid, 1.0, atol=PRECISION_TOL)


@pytest.mark.parametrize("sigma", [(0, 2, 1, 3), [0, 2, 1, 3]])
def test_decompose_permutation_errors(sigma, backend):

    with pytest.raises(TypeError):
        decompose_permutation(backend.cast(sigma, dtype=int), m=2, backend=backend)
    with pytest.raises(ValueError):
        decompose_permutation([0, 2, 1, 3, 10], m=2, backend=backend)
    with pytest.raises(ValueError):
        decompose_permutation(sigma, m=3, backend=backend)


@pytest.mark.parametrize("implementation", ["regular", "fast"])
def test_hadamard_transform_does_not_modify_backend(backend, implementation):
    hadamard = backend.to_numpy(backend.matrices.H).copy()

    # for one qubit, the cached Hadamard matrix must not be modified in place
    hadamard_transform(
        backend.cast(np.array([1.0, 0.0])),
        implementation=implementation,
        backend=backend,
    )
    hadamard_transform(
        backend.cast(np.eye(2)), implementation=implementation, backend=backend
    )
    np.testing.assert_allclose(backend.to_numpy(backend.matrices.H), hadamard)

    circuit = Circuit(1)
    circuit.add(gates.H(0))
    state = backend.to_numpy(backend.execute_circuit(circuit).state())
    np.testing.assert_allclose(np.linalg.norm(state), 1.0, atol=PRECISION_TOL)


@pytest.mark.parametrize("nqubits", [1, 2, 3])
def test_hadamard_transform_implementations_agree(backend, nqubits):
    dim = 2**nqubits
    rng = np.random.default_rng(1234)
    vector = backend.cast(rng.normal(size=dim) + 1j * rng.normal(size=dim))
    matrix = backend.cast(rng.normal(size=(dim, dim)) + 0j)

    for array in (vector, matrix):
        fast = hadamard_transform(array, "fast", backend=backend)
        regular = hadamard_transform(array, "regular", backend=backend)
        backend.assert_allclose(fast, regular, atol=PRECISION_TOL)

    with pytest.raises(TypeError):
        hadamard_transform(backend.cast(np.ones((4, 8))), backend=backend)


@pytest.mark.parametrize(
    "function",
    [
        hellinger_distance,
        hellinger_fidelity,
        total_variation_distance,
        lambda p, q, backend: hellinger_shot_error(p, q, 100, backend=backend),
    ],
)
def test_probability_distances_shape_errors(backend, function):
    uniform = [0.25] * 4

    with pytest.raises(ValueError):
        function(uniform, [1.0], backend=backend)
    with pytest.raises(ValueError):
        function(uniform, [0.5, 0.25, 0.25], backend=backend)


def test_total_variation_distance_dims(backend):
    with pytest.raises(TypeError):
        total_variation_distance(
            backend.cast(np.full((2, 2), 0.25)),
            backend.cast(np.full((2, 2), 0.25)),
            backend=backend,
        )
    with pytest.raises(TypeError):
        total_variation_distance(
            backend.cast(np.array([])), backend.cast(np.array([])), backend=backend
        )


@pytest.mark.parametrize("value", [0, -1])
def test_integrals_non_positive_arguments(backend, value):
    with pytest.raises(ValueError):
        haar_integral(1, value, backend=backend)
    with pytest.raises(ValueError):
        haar_integral(1, 1, samples=value, backend=backend)

    circuit = Circuit(1)
    circuit.add(gates.RX(0, 0.1, trainable=True))
    with pytest.raises(ValueError):
        pqc_integral(circuit, value, 2, backend=backend)
    with pytest.raises(ValueError):
        pqc_integral(circuit, 1, value, backend=backend)


def test_pqc_integral_preserves_circuit_representation(backend):
    circuit = Circuit(2)
    circuit.add(gates.RX(0, 0.1, trainable=True))
    circuit.add(gates.CNOT(0, 1))
    assert circuit.density_matrix is False

    pqc_integral(circuit, 1, 3, backend=backend)

    assert circuit.density_matrix is False


@pytest.mark.parametrize("budget", [0, -1, -2, 3, 6])
def test_decompose_permutation_invalid_budget(backend, budget):
    with pytest.raises(ValueError):
        decompose_permutation([1, 0, 3, 2], budget, backend=backend)
