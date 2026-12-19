from numpy.typing import ArrayLike

from qibo import gates
from qibo.backends import Backend, _check_backend
from qibo.config import raise_error
from qibo.hamiltonians import Hamiltonian, SymbolicHamiltonian
from qibo.models.algorithms._pauli_helpers import _pauli_terms
from qibo.models.algorithms.lcu import lcu_circuit
from qibo.models.circuit import Circuit


def block_encoding_circuit(
    matrix: ArrayLike | Hamiltonian | SymbolicHamiltonian,
    method: str = "dense",
    alpha: float | None = None,
    backend: Backend = None,
) -> tuple[Circuit, float, int]:
    """Creates a block encoding of a matrix.

    Let :math:`A` be ``matrix``, a square matrix that is padded with zeros up to
    dimension :math:`2^{n}` if needed, with :math:`n \\ge 1`. The circuit acts on
    :math:`a` auxiliary qubits, followed by :math:`n` system qubits, and the block of
    its unitary in which the auxiliary qubits start and end in :math:`\\ket{0}` is
    :math:`A / \\alpha`, where :math:`\\alpha` is a normalization. This is a block encoding as in
    Definition 24 of Ref. [1], with zero error, and the zero padding is the embedding of
    that reference. ``matrix`` can also be a Hamiltonian, whose matrix is :math:`A`.
    Both methods have a cost that grows exponentially with :math:`n`, except for
    ``method="lcu"`` with a :class:`qibo.hamiltonians.SymbolicHamiltonian` made of
    Pauli symbols, whose Pauli strings are read from its terms.

    - ``method="dense"``: :math:`a = 1`. With :math:`B = A / \\alpha`, whose singular
      values are at most one, the circuit is a single gate for the unitary dilation

      .. math::
          U = \\begin{pmatrix} B & \\sqrt{\\mathbb{1} - B B^{\\dagger}} \\\\
          \\sqrt{\\mathbb{1} - B^{\\dagger} B} & -B^{\\dagger} \\end{pmatrix},

      where :math:`\\mathbb{1}` is the identity and :math:`B^{\\dagger}` the conjugate
      transpose of :math:`B`. The matrix square roots are computed from the singular
      value decomposition of :math:`B`. In the basis of the singular vectors, :math:`U` is made of
      the :math:`2 \\times 2` blocks of Eq. (4) of Ref. [1].
    - ``method="lcu"``: the matrix is decomposed as a sum of Pauli strings,
      :math:`A = \\sum_{i} c_{i} P_{i}`, with complex coefficients :math:`c_{i}`, and
      the circuit is the one of :func:`qibo.models.lcu_circuit`. The normalization
      is :math:`\\alpha = \\sum_{i} |c_{i}|`, and :math:`a = \\max(1, \\lceil \\log_{2} L
      \\rceil)`, with :math:`L` the number of non-zero coefficients. Pauli strings are trivial
      block encodings of themselves, so this is Lemma 29 of Ref. [1].

    Example:
        Encode :math:`X / 2`, with :math:`X` the Pauli-:math:`X` matrix. The
        amplitudes with the auxiliary qubits in :math:`\\ket{0}` are those of
        :math:`\\ket{1} / 2` for the dense method, and those of :math:`\\ket{1}`
        for the LCU method, whose normalization is :math:`1 / 2`, also when the matrix
        is given as a symbolic Hamiltonian.

        .. testcode::

            from qibo import get_backend
            from qibo.hamiltonians import SymbolicHamiltonian
            from qibo.models import block_encoding_circuit
            from qibo.symbols import X

            backend = get_backend()

            matrix = 0.5 * backend.matrices.X

            circuit, alpha, nauxiliary = block_encoding_circuit(matrix)
            state = circuit().state()[:2]
            print(backend.allclose(state, backend.cast([0.0, 0.5])), alpha, nauxiliary)

            circuit, alpha, nauxiliary = block_encoding_circuit(matrix, method="lcu")
            state = circuit().state()[:2]
            print(backend.allclose(state, backend.cast([0.0, 1.0])), alpha, nauxiliary)

            hamiltonian = SymbolicHamiltonian(0.5 * X(0))
            circuit, alpha, nauxiliary = block_encoding_circuit(hamiltonian, method="lcu")
            state = circuit().state()[:2]
            print(backend.allclose(state, backend.cast([0.0, 1.0])), alpha, nauxiliary)

        .. testoutput::

            True 1.0 1
            True 0.5 1
            True 0.5 1

    Args:
        matrix (ArrayLike or :class:`qibo.hamiltonians.Hamiltonian` or
            :class:`qibo.hamiltonians.SymbolicHamiltonian`): square matrix :math:`A`,
            or Hamiltonian.
        method (str, optional): ``"dense"`` for the unitary dilation or ``"lcu"`` for the
            linear combination of unitaries of the Pauli strings. Defaults to ``"dense"``.
        alpha (float, optional): normalization :math:`\\alpha` if ``method="dense"``,
            which has to be at least the spectral norm of ``matrix``. If ``None``, it is
            the spectral norm if this is larger than one, and one otherwise. It is not
            used by ``method="lcu"``, for which it has to be ``None``. Defaults to
            ``None``.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be
            used in the calculation. If ``None``, it uses the current backend.
            Defaults to ``None``.

    Returns:
        tuple: circuit on :math:`a + n` qubits, with the auxiliary qubits at the first
        qubits, the normalization :math:`\\alpha`, and the number :math:`a` of auxiliary
        qubits. The circuit and the number of auxiliary qubits are the arguments of
        :func:`qibo.models.qsvt_circuit`.

    References:
        1. A. Gilyén, Y. Su, G. H. Low, and N. Wiebe, *Quantum singular value
        transformation and beyond: exponential improvements for quantum matrix
        arithmetics*, `Proceedings of the 51st Annual ACM SIGACT Symposium on Theory
        of Computing (STOC '19), 193-204 (2019)
        <https://doi.org/10.1145/3313276.3316366>`_.
    """
    backend = _check_backend(backend)

    if method not in ("dense", "lcu"):
        raise_error(ValueError, f"Unknown ``method`` {method}. Use 'dense' or 'lcu'.")

    if method == "lcu" and alpha is not None:
        raise_error(ValueError, "``alpha`` is not used if ``method='lcu'``.")

    if method == "lcu" and isinstance(matrix, SymbolicHamiltonian):
        nqubits = matrix.nqubits
        terms = _pauli_terms(matrix, None, "matrix", backend=backend)
        return _pauli_lcu(terms, nqubits, backend)

    if isinstance(matrix, (Hamiltonian, SymbolicHamiltonian)):
        matrix = matrix.matrix

    matrix = backend.cast(matrix, dtype="complex128")
    if len(matrix.shape) != 2 or matrix.shape[0] != matrix.shape[1]:
        raise_error(
            ValueError,
            f"``matrix`` must be square, but has shape {tuple(matrix.shape)}.",
        )

    norm = float(backend.matrix_norm(matrix, order=2))
    if alpha is None:
        alpha = max(norm, 1.0)
    elif alpha <= 0.0 or norm > alpha * (1.0 + 1e-12):
        raise_error(
            ValueError,
            f"``alpha`` must be positive and at least the spectral norm {norm} "
            + f"of ``matrix``, but is {alpha}.",
        )

    # zero-padding up to the next power of two
    dim = matrix.shape[0]
    nqubits = max((dim - 1).bit_length(), 1)
    padding = 2**nqubits - dim
    if padding > 0:
        matrix = backend.concatenate(
            (matrix, backend.zeros((dim, padding), dtype="complex128")), axis=1
        )
        matrix = backend.concatenate(
            (matrix, backend.zeros((padding, 2**nqubits), dtype="complex128")), axis=0
        )

    if method == "lcu":
        from qibo.quantum_info import pauli_basis  # circular import

        # coefficients of the Pauli strings, whose index in base four has the Pauli
        # matrix I, X, Y, Z of the first qubit as its most significant digit
        basis = pauli_basis(nqubits, vectorize=True, order="row", backend=backend)
        coefficients = backend.matmul(
            backend.conj(basis), backend.reshape(matrix, (-1,))
        ) / (2**nqubits)

        magnitudes = backend.abs(coefficients)
        indices = backend.nonzero(magnitudes > 1e-12 * backend.max(magnitudes))[0]
        if len(indices) == 0:
            raise_error(ValueError, "``matrix`` must have a non-zero element.")

        terms = []
        for index in indices:
            # the base-four digits of the index, from the last qubit to the first
            remainder = int(index)
            letters = []
            for _ in range(nqubits):
                remainder, digit = divmod(remainder, 4)
                letters.append("IXYZ"[digit])
            pauli = "".join(reversed(letters))
            terms.append((pauli, coefficients[index]))

        return _pauli_lcu(terms, nqubits, backend)

    matrix = matrix / alpha

    # sqrt(1 - B B^dagger) = W sqrt(1 - s^2) W^dagger and
    # sqrt(1 - B^dagger B) = V sqrt(1 - s^2) V^dagger, with B = W diag(s) V^dagger
    left, singular_values, right = backend.singular_value_decomposition(matrix)
    roots = backend.sqrt(backend.maximum(1.0 - singular_values**2, 0.0))
    left_root = backend.matmul(left * roots, backend.dagger(left))
    right_root = backend.matmul(backend.dagger(right) * roots, right)

    dilation = backend.concatenate(
        (
            backend.concatenate((matrix, left_root), axis=1),
            backend.concatenate((right_root, -backend.dagger(matrix)), axis=1),
        ),
        axis=0,
    )

    circuit = Circuit(nqubits + 1)
    circuit.add(gates.Unitary(dilation, *range(nqubits + 1)))

    return circuit, float(alpha), 1


def shifted_block_encoding(
    block_encoding: Circuit,
    alpha: float,
    nauxiliary: int,
    shift: float,
    backend: Backend = None,
) -> tuple[Circuit, float, int]:
    """Creates a block encoding of a matrix shifted by a multiple of the identity.

    Let :math:`U` be the unitary of ``block_encoding``, which acts on :math:`a` auxiliary
    qubits followed by :math:`n` system qubits, and block-encodes :math:`A / \\alpha`. The
    circuit block-encodes

    .. math::
        \\frac{A - \\mu \\, \\mathbb{1}}{\\alpha + |\\mu|} \\, ,

    where :math:`\\mu` is ``shift`` and :math:`\\mathbb{1}` is the identity. It is the
    :func:`qibo.models.lcu_circuit` of :math:`U` and of the identity, with coefficients
    :math:`\\alpha` and :math:`-\\mu`, *i.e.* Lemma 29 of Ref. [1], and it queries :math:`U`
    once, controlled by one extra auxiliary qubit. It is used, *e.g.*, to filter the
    eigenstates of :math:`A` below :math:`\\mu` with :func:`qibo.models.sign_polynomial`, as
    in Ref. [2].

    Example:
        Shift the Pauli-:math:`Z` matrix by :math:`\\mu = 1/2`. The amplitude of
        :math:`\\ket{0}` with the auxiliary qubits in :math:`\\ket{0}` is
        :math:`(1 - 1/2) / (1 + 1/2) = 1/3`.

        .. testcode::

            from qibo import get_backend
            from qibo.models import block_encoding_circuit, shifted_block_encoding

            backend = get_backend()

            circuit, alpha, nauxiliary = block_encoding_circuit(backend.matrices.Z)
            circuit, alpha, nauxiliary = shifted_block_encoding(circuit, alpha, nauxiliary, 0.5)

            state = circuit().state()
            print(backend.allclose(state[0], 1 / 3), alpha, nauxiliary)

        .. testoutput::

            True 1.5 2

    Args:
        block_encoding (:class:`qibo.models.circuit.Circuit`): circuit that implements
            :math:`U`, with its auxiliary qubits at the first qubits.
        alpha (float): normalization :math:`\\alpha > 0` of ``block_encoding``.
        nauxiliary (int): number :math:`a` of auxiliary qubits of ``block_encoding``,
            between :math:`0` and its number of qubits minus one.
        shift (float): shift :math:`\\mu`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be
            used in the calculation. If ``None``, it uses the current backend.
            Defaults to ``None``.

    Returns:
        tuple: circuit on :math:`a + n + 1` qubits, with the auxiliary qubits at the first
        qubits, the normalization :math:`\\alpha + |\\mu|`, and the number :math:`a + 1` of
        auxiliary qubits. The circuit and the number of auxiliary qubits are the arguments
        of :func:`qibo.models.qsvt_circuit`.

    References:
        1. A. Gilyén, Y. Su, G. H. Low, and N. Wiebe, *Quantum singular value
        transformation and beyond: exponential improvements for quantum matrix
        arithmetics*, `Proceedings of the 51st Annual ACM SIGACT Symposium on Theory
        of Computing (STOC '19), 193-204 (2019)
        <https://doi.org/10.1145/3313276.3316366>`_.
        2. L. Lin and Y. Tong, *Near-optimal ground state preparation*, `Quantum 4, 372
        (2020) <https://doi.org/10.22331/q-2020-12-14-372>`_.
    """
    if alpha <= 0.0:
        raise_error(ValueError, f"``alpha`` must be positive, but is {alpha}.")

    if not 0 <= nauxiliary < block_encoding.nqubits:
        raise_error(
            ValueError,
            f"``nauxiliary`` must be between 0 and {block_encoding.nqubits - 1}, "
            + f"but is {nauxiliary}.",
        )

    identity = Circuit(block_encoding.nqubits)
    circuit, normalization, nextra = lcu_circuit(
        [block_encoding, identity], [alpha, -shift], backend=backend
    )

    return circuit, normalization, nauxiliary + nextra


def _pauli_lcu(
    terms: list[tuple[str, complex]], nqubits: int, backend: Backend
) -> tuple[Circuit, float, int]:
    """Creates the linear combination of unitaries of a sum of Pauli strings.

    Args:
        terms (list): tuples ``(pauli, coefficient)`` of the Pauli strings and their
            complex coefficients. The :math:`j`-th letter of the string, among ``"IXYZ"``,
            is the Pauli matrix applied to the :math:`j`-th qubit.
        nqubits (int): number of qubits of the Pauli strings.
        backend (:class:`qibo.backends.abstract.Backend`): backend to be used in the
            calculation.

    Returns:
        tuple: outputs of :func:`qibo.models.lcu_circuit`, which are the circuit, the
        normalization :math:`\\sum_{i} |c_{i}|`, and the number of auxiliary qubits.
    """
    unitaries, coefficients = [], []
    for pauli, coefficient in terms:
        unitary = Circuit(nqubits)
        for qubit, letter in enumerate(pauli):
            if letter != "I":
                unitary.add(getattr(gates, letter)(qubit))
        unitaries.append(unitary)
        coefficients.append(coefficient)

    coefficients = backend.cast(coefficients, dtype="complex128")

    return lcu_circuit(unitaries, coefficients, backend=backend)
