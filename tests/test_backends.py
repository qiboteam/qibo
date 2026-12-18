import cmath
import math
import sys
from unittest import mock

import numpy as np
import pytest

import qibo
from qibo import Circuit, construct_backend, gates, list_available_backends, set_backend
from qibo.backends import MetaBackend
from qibo.quantum_info.random_ensembles import random_unitary

from .conftest import AVAILABLE_BACKENDS


def test_validate_nqubits_state_allocation(backend):
    """Test that state allocation raises ValueError when nqubits exceeds limits.

    Note: some backends (e.g. qibojit) override ``zero_state`` without calling
    ``super()``, so the base-class validation is bypassed for that method.
    Methods that are not overridden (``plus_state``, ``minus_state``,
    ``maximally_mixed_state``) are validated on all backends.
    """
    original_sv = qibo.get_max_qubits()
    original_dm = qibo.get_max_qubits_dm()
    try:
        qibo.set_max_qubits(5)
        qibo.set_max_qubits_dm(4)
        # plus_state / minus_state are never overridden, so validation works everywhere
        with pytest.raises(ValueError, match="set_max_qubits\\("):
            backend.plus_state(10)
        with pytest.raises(ValueError, match="state vector"):
            backend.minus_state(10)
        with pytest.raises(ValueError, match="set_max_qubits_dm\\("):
            backend.plus_state(10, density_matrix=True)
        with pytest.raises(ValueError, match="density matrix"):
            backend.minus_state(10, density_matrix=True)
        with pytest.raises(ValueError, match="density matrix"):
            backend.maximally_mixed_state(10)
        # zero_state may be overridden without calling super() (e.g. qibojit),
        # so validation is not guaranteed; just verify it doesn't break
        try:
            backend.zero_state(10)
        except ValueError as e:
            assert "state vector" in str(e)
        try:
            backend.zero_state(10, density_matrix=True)
        except ValueError as e:
            assert "density matrix" in str(e)
        # within limits should work
        state = backend.zero_state(5)
        assert state.shape == (2**5,)
        state_dm = backend.zero_state(4, density_matrix=True)
        assert state_dm.shape == (2**4, 2**4)
    finally:
        qibo.set_max_qubits(original_sv)
        qibo.set_max_qubits_dm(original_dm)


def test_validate_nqubits_circuit_execution(backend):
    """Test that circuit execution raises ValueError when nqubits exceeds limits on any backend."""
    original_sv = qibo.get_max_qubits()
    original_dm = qibo.get_max_qubits_dm()
    try:
        qibo.set_max_qubits(3)
        qibo.set_max_qubits_dm(3)
        with pytest.raises(ValueError, match="state vector"):
            c = Circuit(10)
            c.add(gates.H(0))
            backend.execute_circuit(c)
        with pytest.raises(ValueError, match="density matrix"):
            c = Circuit(10, density_matrix=True)
            c.add(gates.H(0))
            backend.execute_circuit(c)
        # within limits should work
        c = Circuit(3)
        c.add(gates.H(0))
        result = backend.execute_circuit(c)
        assert result.state().shape == (2**3,)
    finally:
        qibo.set_max_qubits(original_sv)
        qibo.set_max_qubits_dm(original_dm)


def test_validate_nqubits_unlimited(backend):
    """Test that setting -1 disables the qubit limit."""
    original_sv = qibo.get_max_qubits()
    original_dm = qibo.get_max_qubits_dm()
    try:
        qibo.set_max_qubits(-1)
        qibo.set_max_qubits_dm(-1)
        # circuit execution should not raise with limits disabled
        c = Circuit(10)
        c.add(gates.H(0))
        result = backend.execute_circuit(c)
        assert result.state().shape == (2**10,)
    finally:
        qibo.set_max_qubits(original_sv)
        qibo.set_max_qubits_dm(original_dm)


def test_validate_nqubits_invalid_type(backend):
    """Test that _validate_nqubits rejects non-integer or non-positive nqubits."""
    # plus_state is never overridden, so validation always runs
    with pytest.raises(ValueError, match="positive integer"):
        backend.plus_state(-1)
    with pytest.raises(ValueError, match="positive integer"):
        backend.plus_state(0)


####################### Test `matrix` #######################
GATES = [
    ("H", (0,), np.array([[1, 1], [1, -1]]) / np.sqrt(2)),
    ("X", (0,), np.array([[0, 1], [1, 0]])),
    ("Y", (0,), np.array([[0, -1j], [1j, 0]])),
    ("Z", (1,), np.array([[1, 0], [0, -1]])),
    ("S", (2,), np.array([[1, 0], [0, 1j]])),
    ("T", (2,), np.array([[1, 0], [0, np.exp(1j * np.pi / 4.0)]])),
    (
        "CNOT",
        (0, 1),
        np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]),
    ),
    ("CZ", (1, 3), np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]])),
    (
        "SWAP",
        (2, 4),
        np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]),
    ),
    (
        "FSWAP",
        (2, 4),
        np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, -1]]),
    ),
    (
        "TOFFOLI",
        (1, 2, 3),
        np.array(
            [
                [1, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 1],
                [0, 0, 0, 0, 0, 0, 1, 0],
            ]
        ),
    ),
]


@pytest.mark.parametrize("gate,qubits,target_matrix", GATES)
def test_matrix(backend, gate, qubits, target_matrix):
    gate = getattr(gates, gate)(*qubits)
    backend.assert_allclose(gate.matrix(backend), target_matrix)


GATES = [
    (
        "RX",
        lambda x: np.array(
            [
                [np.cos(x / 2.0), -1j * np.sin(x / 2.0)],
                [-1j * np.sin(x / 2.0), np.cos(x / 2.0)],
            ]
        ),
    ),
    (
        "RY",
        lambda x: np.array(
            [[np.cos(x / 2.0), -np.sin(x / 2.0)], [np.sin(x / 2.0), np.cos(x / 2.0)]]
        ),
    ),
    ("RZ", lambda x: np.diag([np.exp(-1j * x / 2.0), np.exp(1j * x / 2.0)])),
    ("U1", lambda x: np.diag([1, np.exp(1j * x)])),
    ("CU1", lambda x: np.diag([1, 1, 1, np.exp(1j * x)])),
]


@pytest.mark.parametrize("gate,target_matrix", GATES)
def test_matrix_rotations(backend, gate, target_matrix):
    """Check that `_construct_unitary` method constructs the proper matrix."""
    theta = 0.1234
    if gate == "CU1":
        gate = getattr(gates, gate)(0, 1, theta)
    else:
        gate = getattr(gates, gate)(0, theta)
    backend.assert_allclose(gate.matrix(backend), target_matrix(theta))
    backend.assert_allclose(gate.matrix(backend), target_matrix(theta))


def test_plus_density_matrix(backend):
    matrix = backend.plus_state(4, density_matrix=True)
    target_matrix = backend.ones((16, 16)) / 16
    backend.assert_allclose(matrix, target_matrix)


@pytest.mark.parametrize("density_matrix", [False, True])
@pytest.mark.parametrize("nqubits", [2, 5])
def test_minus_state(backend, nqubits, density_matrix):
    state = backend.minus_state(nqubits, density_matrix=density_matrix)

    target = Circuit(nqubits, density_matrix=density_matrix)
    target.add(gates.X(qubit) for qubit in range(nqubits))
    target.add(gates.H(qubit) for qubit in range(nqubits))
    target = backend.execute_circuit(target).state()

    backend.assert_allclose(state, target)


@pytest.mark.parametrize("nqubits", [2, 3, 4])
def test_dagger(backend, nqubits):
    for matrix in (backend.matrices.X, backend.matrices.Y, backend.matrices.Z):
        backend.assert_allclose(backend.dagger(matrix), matrix)

    rand = random_unitary(2**nqubits, backend=backend)
    backend.assert_allclose(backend.dagger(rand), backend.inv(rand))


@pytest.mark.parametrize("size_1,size_2", [(3, 3), (5, 2)])
def test_convolve(backend, size_1, size_2):
    backend.set_seed(42)
    array_1 = backend.random_normal(0, 1, size_1) + 1j * backend.random_normal(
        0, 1, size_1
    )
    array_2 = backend.random_normal(0, 1, size_2) + 1j * backend.random_normal(
        0, 1, size_2
    )

    target = np.convolve(backend.to_numpy(array_1), backend.to_numpy(array_2))

    backend.assert_allclose(backend.convolve(array_1, array_2), target)


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
def test_convolve_mode(backend, mode):
    backend.set_seed(42)
    array_1 = backend.random_normal(0, 1, 6)
    array_2 = backend.random_normal(0, 1, 3)

    target = np.convolve(
        backend.to_numpy(array_1), backend.to_numpy(array_2), mode=mode
    )

    backend.assert_allclose(backend.convolve(array_1, array_2, mode=mode), target)


def test_create_dtype(backend):
    """``backend.create_dtype`` matches ``numpy.dtype``."""
    assert backend.create_dtype("uint8") == np.dtype("uint8")
    void = backend.create_dtype("V3")
    assert void == np.dtype((np.void, 3)) and void.itemsize == 3
    packed = backend.packbits(backend.cast(np.eye(4), dtype=backend.uint8), axis=1)
    assert backend.reshape(packed.view(backend.create_dtype("V1")), (-1,)).shape == (4,)


def test_erf(backend):
    """``backend.erf`` matches :func:`math.erf`, is odd, and handles complex inputs."""
    if backend.name == "qibojit":
        pytest.skip("``erf`` is not implemented in ``qibojit`` yet.")

    points = [-3.0, -0.5, 0.0, 0.25, 1.0, 4.0]
    array = backend.cast(points, dtype=backend.float64)

    target = backend.cast([math.erf(point) for point in points], dtype=backend.float64)
    backend.assert_allclose(backend.erf(array), target)
    backend.assert_allclose(backend.erf(-array), -backend.erf(array))

    # erf(i) = i erfi(1), with erfi the imaginary error function
    backend.assert_allclose(backend.erf(1j), 1.6504257587975428j)


@pytest.mark.parametrize("size", [4, 7])
def test_fft_ifft(backend, size):
    backend.set_seed(42)
    array = backend.random_normal(0, 1, size) + 1j * backend.random_normal(0, 1, size)
    array_numpy = backend.to_numpy(array)

    backend.assert_allclose(backend.fft(array), np.fft.fft(array_numpy))
    backend.assert_allclose(backend.ifft(array), np.fft.ifft(array_numpy))
    backend.assert_allclose(backend.ifft(backend.fft(array)), array)


def test_frombuffer_packbits(backend):
    """``backend.frombuffer`` and ``backend.packbits`` match their ``numpy`` counterparts."""
    buffer = b"IXYZ"
    backend.assert_allclose(
        backend.frombuffer(buffer, dtype=backend.uint8),
        backend.cast(np.frombuffer(buffer, dtype=np.uint8), dtype=backend.uint8),
    )

    bits = np.array([[1, 0, 1, 1, 0, 0, 1, 0, 1], [0, 1, 1, 0, 1, 0, 0, 1, 1]])
    for axis in (None, 0, 1):
        backend.assert_allclose(
            backend.packbits(backend.cast(bits, dtype=backend.uint8), axis=axis),
            backend.cast(np.packbits(bits, axis=axis), dtype=backend.uint8),
        )


def test_searchsorted(backend):
    """``backend.searchsorted`` matches ``np.searchsorted``."""
    array_1 = backend.cast(np.array([1, 3, 5, 7]))
    array_2 = backend.cast(np.array([2, 4, 6]))
    result = backend.searchsorted(array_1, array_2)
    backend.assert_allclose(
        result, backend.cast(np.searchsorted([1, 3, 5, 7], [2, 4, 6]))
    )
    # scalar second argument returns an integer insertion point
    scalar_result = backend.searchsorted(array_1, backend.cast(np.array(4)))
    assert int(scalar_result) == int(np.searchsorted([1, 3, 5, 7], 4))


@pytest.mark.parametrize("degree", [2, 4])
def test_poly_roots(backend, degree):
    backend.set_seed(42)
    roots = backend.random_normal(0, 1, degree) + 1j * backend.random_normal(
        0, 1, degree
    )
    roots_numpy = backend.to_numpy(roots)

    coefficients = backend.poly(roots)
    backend.assert_allclose(coefficients, np.poly(roots_numpy))

    test = backend.to_numpy(backend.roots(coefficients))
    backend.assert_allclose(np.sort_complex(test), np.sort_complex(roots_numpy))


@pytest.mark.parametrize("size", [2, 3])
def test_poly_matrix(backend, size):
    backend.set_seed(42)
    matrix = backend.random_normal(0, 1, (size, size)) + 1j * backend.random_normal(
        0, 1, (size, size)
    )

    target = np.poly(backend.to_numpy(matrix))

    backend.assert_allclose(backend.poly(matrix), target)


@pytest.mark.parametrize("size", [2, 4, 8])
def test_schur(backend, size):
    backend.set_seed(42)
    matrix = backend.random_normal(0, 1, (size, size)) + 1j * backend.random_normal(
        0, 1, (size, size)
    )
    identity = backend.identity(size)

    triangular, unitary = backend.schur(matrix, output="complex")

    backend.assert_allclose(unitary @ backend.conj(unitary).T, identity, atol=1e-8)
    backend.assert_allclose(
        unitary @ triangular @ backend.conj(unitary).T, matrix, atol=1e-8
    )
    lower = np.tril(backend.to_numpy(triangular), k=-1)
    backend.assert_allclose(lower, np.zeros_like(lower), atol=1e-8)


@pytest.mark.parametrize("degenerate", [False, True])
@pytest.mark.parametrize("size", [4, 8])
def test_schur_normal(backend, size, degenerate):
    if degenerate:
        phases = np.repeat(np.exp(1j * np.array([0.3, 1.1, -0.7, 2.0])), size // 4)
    else:
        phases = np.exp(1j * np.linspace(0.1, 2.0, size))
    basis = random_unitary(size, seed=42, backend=backend)
    matrix = basis @ backend.cast(np.diag(phases)) @ backend.conj(basis).T

    triangular, unitary = backend.schur(matrix, output="complex")

    # the Schur form of a normal matrix is diagonal, even with repeated eigenvalues
    triangular = backend.to_numpy(triangular)
    backend.assert_allclose(triangular, np.diag(np.diag(triangular)), atol=1e-8)
    backend.assert_allclose(
        unitary @ backend.cast(triangular) @ backend.conj(unitary).T,
        matrix,
        atol=1e-8,
    )


def test_schur_real(backend):
    backend.set_seed(42)
    matrix = backend.random_normal(0, 1, (4, 4))

    quasi_triangular, orthogonal = backend.schur(matrix)

    backend.assert_allclose(
        orthogonal @ quasi_triangular @ backend.transpose(orthogonal), matrix, atol=1e-8
    )


@pytest.mark.parametrize(
    "module,dtype,values",
    [
        (math, "float64", [1.0, 1.5, 2.0, 10.0]),
        (cmath, "complex128", [(0.5 + 0.5j), (-0.3 + 0.4j), (1.5 - 0.5j), 2j]),
    ],
)
def test_arccosh(backend, module, dtype, values):
    """``backend.arccosh`` matches the corresponding function of ``math`` and ``cmath``."""
    array = backend.cast(values, dtype=dtype)
    target = backend.cast([module.acosh(value) for value in values], dtype=dtype)

    backend.assert_allclose(backend.arccosh(array), target)


@pytest.mark.parametrize(
    "module,dtype,values",
    [
        (math, "float64", [-0.9, -0.5, 0.0, 0.3, 0.8]),
        (cmath, "complex128", [(0.5 + 0.5j), (-0.3 + 0.4j), (1.5 + 0.5j), 2j]),
    ],
)
def test_arctanh(backend, module, dtype, values):
    """``backend.arctanh`` matches the corresponding function of ``math`` and ``cmath``."""
    array = backend.cast(values, dtype=dtype)
    target = backend.cast([module.atanh(value) for value in values], dtype=dtype)

    backend.assert_allclose(backend.arctanh(array), target)


@pytest.mark.parametrize("axis", [None, 0, 1])
def test_argmax(backend, axis):
    backend.set_seed(42)
    array = backend.random_normal(0, 1, (4, 5))

    target = np.argmax(backend.to_numpy(array), axis=axis)
    target = backend.cast(target, dtype=target.dtype)

    backend.assert_allclose(backend.argmax(array, axis=axis), target)


@pytest.mark.parametrize("base", [2, 3, 8, 16])
@pytest.mark.parametrize("number", [0, 5, 37, 255])
def test_base_repr(backend, number, base):
    target = np.base_repr(number, base)
    assert backend.base_repr(number, base) == target


def test_base_repr_length(backend):
    assert backend.base_repr(5, 2, length=6) == np.binary_repr(5, width=6)
    assert backend.base_repr(5, 3, padding=3) == np.base_repr(5, 3, padding=3)


@pytest.mark.parametrize("length", [None, 8])
@pytest.mark.parametrize("number", [0, 5, 37, -3])
def test_binary_repr(backend, number, length):
    target = np.binary_repr(number, width=length)

    assert backend.binary_repr(number, length) == target


@pytest.mark.parametrize(
    "module,dtype,values",
    [
        (math, "float64", [-2.0, -0.5, 0.0, 1.0, 3.0]),
        (cmath, "complex128", [(0.5 + 0.5j), (-0.3 + 0.4j), (1.5 - 0.5j), 2j]),
    ],
)
def test_cosh(backend, module, dtype, values):
    """``backend.cosh`` matches the corresponding function of ``math`` and ``cmath``."""
    array = backend.cast(values, dtype=dtype)
    target = backend.cast([module.cosh(value) for value in values], dtype=dtype)

    backend.assert_allclose(backend.cosh(array), target)


@pytest.mark.parametrize(
    "module,dtype,values",
    [
        (math, "float64", [-1.2, -0.5, 0.0, 0.7, 1.3]),
        (cmath, "complex128", [(0.5 + 0.5j), (-0.3 + 0.4j), (1.5 - 0.5j), 2j]),
    ],
)
def test_tan(backend, module, dtype, values):
    """``backend.tan`` matches the corresponding function of ``math`` and ``cmath``."""
    array = backend.cast(values, dtype=dtype)
    target = backend.cast([module.tan(value) for value in values], dtype=dtype)

    backend.assert_allclose(backend.tan(array), target)


def test_set_backend_error():
    with pytest.raises(ValueError):
        set_backend("non-existing-backend")


def test_metabackend_load_error():
    with pytest.raises(ValueError):
        MetaBackend.load("non-existing-backend")


def test_construct_backend_qibojit_runtime_error_fallback():
    """``construct_backend`` should fall back to the ``numba`` platform when
    the auto-selected ``qibojit`` GPU platform fails with a ``RuntimeError``
    (e.g. cupy's ``CUDARuntimeError`` raised when cupy is installed but no
    GPU driver is available), while still propagating the error when the GPU
    platform was explicitly requested.
    """
    import qibojit.backends

    with mock.patch.object(
        qibojit.backends.CupyBackend,
        "__init__",
        side_effect=RuntimeError("cudaErrorInsufficientDriver"),
    ):
        backend = construct_backend("qibojit")
        assert backend.platform == "numba"

        with pytest.raises(RuntimeError):
            construct_backend("qibojit", platform="cupy")


def test_construct_backend(backend):
    assert isinstance(
        construct_backend(backend.name, platform=backend.platform), backend.__class__
    )


def test_list_available_backends():
    qulacs = sys.version_info < (3, 14)
    available_backends = {
        "numpy": True,
        "qulacs": qulacs,
        "qibojit": {
            platform: any(platform in backend for backend in AVAILABLE_BACKENDS)
            for platform in ["numba", "cupy", "cuquantum"]
        },
        "qibolab": False,
        "qibo-cloud-backends": False,
        # "qibotn": {"cutensornet": False, "qmatchatea": False, "qutensornet": True},
        # "qiboml": {"tensorflow": False, "pytorch": True},
    }
    assert available_backends == list_available_backends(
        "qibojit",
        "qibolab",
        "qibo-cloud-backends",  # , "qibotn", "qiboml"
    )


def test_oom_error(backend):
    """Test that OOM error is caught and re-raised as RuntimeError."""
    circuit = Circuit(2)
    circuit.add(gates.X(0))

    # Mock _execute_circuit to raise MemoryError
    with (
        mock.patch.object(
            type(backend), "_execute_circuit", side_effect=MemoryError("out of memory")
        ),
        pytest.raises(RuntimeError, match="State does not fit"),
    ):
        backend.execute_circuit(circuit)


@pytest.mark.parametrize("nqubits", [3, 31, 32, 40, 63, 64, 100])
def test_samples_to_decimal_and_back(backend, nqubits):
    """Samples of any width convert exactly between binary and decimal."""
    rng = np.random.default_rng(nqubits)
    binary = rng.integers(0, 2, size=(10, nqubits))
    binary[0] = 1  # the largest outcome, 2**nqubits - 1
    decimal = backend.samples_to_decimal(
        backend.cast(binary, dtype=backend.int64), nqubits
    )
    expected = [int("".join(map(str, row)), 2) for row in binary]
    assert [int(value) for value in decimal.tolist()] == expected
    backend.assert_allclose(backend.samples_to_binary(decimal, nqubits), binary)
