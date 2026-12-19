import math
from collections.abc import Callable

from qibo.backends import Backend, _check_backend
from qibo.config import raise_error
from qibo.models.algorithms.qaa import _check_circuits
from qibo.models.algorithms.qae import BAE
from qibo.models.algorithms.qsvt import spectral_projector
from qibo.models.circuit import Circuit


def ground_energy_search(
    block_encoding: Circuit,
    alpha: float,
    nauxiliary: int,
    initial_state: Circuit,
    gamma: float,
    precision: float,
    failure_probability: float,
    method: str = "qae",
    backend: Backend = None,
) -> tuple[float, float]:
    """Locates the ground energy of a Hamiltonian with a binary search.

    Let ``block_encoding`` block-encode :math:`H / \\alpha`, with :math:`H` Hermitian, ground
    energy :math:`\\lambda_{0}`, and :math:`m` auxiliary qubits, and let ``initial_state`` prepare
    a state :math:`\\ket{\\phi_{0}} = U_{I} \\ket{0}` whose overlap with the ground state is at
    least :math:`\\gamma`. This is Algorithm 1 of Ref. [1], which returns an interval
    :math:`(x_{L}, x_{U})` of length at most :math:`3 h` with :math:`x_{L} < \\lambda_{0} <
    x_{U}`, with probability at least :math:`1 - \\vartheta`.

    The interval :math:`[-\\alpha, \\alpha]` is split by the grid points :math:`x_{k} = -\\alpha + k
    h`, for :math:`k = 0, \\dots, G`, with :math:`G = \\lceil 2 \\alpha / h_{0} \\rceil` and
    :math:`h = 2 \\alpha / G \\leq h_{0}`, where :math:`h_{0}` is ``precision``. At each step,
    the bit :math:`B_{k}` tells whether :math:`\\lambda_{0} \\leq x_{k - 1}`, giving :math:`1`, or
    :math:`\\lambda_{0} \\geq x_{k + 1}`, giving :math:`0`. It is the output of
    :func:`qibo.models.BAE` and
    :func:`qibo.quantum_info.estimate_binary_amplitude`, with thresholds :math:`\\gamma / 4` and
    :math:`3 \\gamma / 4`, on the circuit

    .. math::
        \\text{PROJ}(x_{k}, h / (2 \\alpha), \\gamma / 2) \\, (\\mathbb{1} \\otimes U_{I}) \\, ,

    where :math:`\\text{PROJ}` is the projector of :func:`qibo.models.spectral_projector` and
    :math:`\\mathbb{1}` is the identity on its :math:`m + 3` auxiliary qubits. Each binary
    amplitude estimation fails with probability at most :math:`\\vartheta / (2 \\log_{2}(4
    \\alpha / h))`, and at most :math:`2 \\lceil \\log_{2} G \\rceil` of them are run.

    Example:
        The ground energy of :math:`Z / 2`, with :math:`Z` the Pauli-:math:`Z` matrix, is
        :math:`-1/2`, and :math:`\\ket{1}` is its ground state.

        .. testcode::

            from qibo import Circuit, gates, get_backend
            from qibo.models import block_encoding_circuit, ground_energy_search

            backend = get_backend()

            block, alpha, nauxiliary = block_encoding_circuit(backend.matrices.Z / 2)
            initial_state = Circuit(1)
            initial_state.add(gates.X(0))

            lower, upper = ground_energy_search(
                block, alpha, nauxiliary, initial_state, 1.0, 0.3, 0.01, method="sampling"
            )
            print(lower < -0.5 < upper, upper - lower <= 3 * 0.3)

        .. testoutput::

            True True

    Args:
        block_encoding (:class:`qibo.models.circuit.Circuit`): circuit that block-encodes
            :math:`H / \\alpha`, with its auxiliary qubits at the first qubits, *e.g.* from
            :func:`qibo.models.block_encoding_circuit`.
        alpha (float): normalization :math:`\\alpha > 0` of ``block_encoding``.
        nauxiliary (int): number :math:`m` of auxiliary qubits of ``block_encoding``.
        initial_state (:class:`qibo.models.circuit.Circuit`): circuit :math:`U_{I}` on the
            system qubits of ``block_encoding``, which cannot contain measurements.
        gamma (float): lower bound :math:`\\gamma` of the overlap of :math:`\\ket{\\phi_{0}}`
            with the ground state, in :math:`(0, 1]`.
        precision (float): maximum spacing :math:`h_{0} > 0` of the grid.
        failure_probability (float): probability :math:`\\vartheta` that the interval does
            not contain :math:`\\lambda_{0}`, in :math:`(0, 1)`.
        method (str, optional): method of :func:`qibo.models.BAE`,
            ``"qae"`` or ``"sampling"``. Defaults to ``"qae"``.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be
            used in the calculation. If ``None``, it uses the current backend.
            Defaults to ``None``.

    Returns:
        tuple: energies :math:`x_{L}` and :math:`x_{U}` of the interval.

    References:
        1. L. Lin and Y. Tong, *Near-optimal ground state preparation*, `Quantum 4, 372
        (2020) <https://doi.org/10.22331/q-2020-12-14-372>`_.
    """
    from qibo.quantum_info import estimate_binary_amplitude  # circular import

    backend = _check_backend(backend)

    nsystem = _check_circuits(initial_state=initial_state)

    if method not in ("qae", "sampling"):
        raise_error(
            ValueError, f"Unknown ``method`` {method}. Use 'qae' or 'sampling'."
        )

    if alpha <= 0.0:
        raise_error(ValueError, f"``alpha`` must be positive, but is {alpha}.")

    if nsystem != block_encoding.nqubits - nauxiliary:
        raise_error(
            ValueError,
            "``initial_state`` must act on the "
            + f"{block_encoding.nqubits - nauxiliary} system qubits of ``block_encoding``, "
            + f"but acts on {nsystem}.",
        )

    if not 0.0 < gamma <= 1.0:
        raise_error(ValueError, f"``gamma`` must be in (0, 1], but is {gamma}.")

    if precision <= 0.0:
        raise_error(ValueError, f"``precision`` must be positive, but is {precision}.")

    if not 0.0 < failure_probability < 1.0:
        raise_error(
            ValueError,
            f"``failure_probability`` must be in (0, 1), but is {failure_probability}.",
        )

    ngrid = math.ceil(2 * alpha / precision)
    step = 2 * alpha / ngrid
    delta = failure_probability / (2 * math.log2(4 * alpha / step))
    thresholds = (gamma / 4, 3 * gamma / 4)

    def decide(index: int) -> int:
        projector, nfilter = spectral_projector(
            block_encoding,
            alpha,
            nauxiliary,
            -alpha + index * step,
            delta=step / (2 * alpha),
            epsilon=gamma / 2,
            backend=backend,
        )
        algorithm = Circuit(projector.nqubits)
        algorithm.add(initial_state.on_qubits(*range(nfilter, projector.nqubits)))
        algorithm.add(projector)

        circuit, nshots = BAE(algorithm, nfilter, *thresholds, delta, method=method)
        result = backend.execute_circuit(circuit, nshots=nshots)

        return estimate_binary_amplitude(result, *thresholds, method=method)

    lower, upper = _binary_search(decide, ngrid)

    return -alpha + lower * step, -alpha + upper * step


def _binary_search(decide: Callable[[int], int], ngrid: int) -> tuple[int, int]:
    """Runs the binary search of Algorithm 1 of Ref. [1] on the indices of a grid.

    Following Table 2 of Ref. [1], with :math:`k` the middle index, the pair of bits
    :math:`(B_{k}, B_{k + 1})` either moves the upper index to :math:`k + 1`, for :math:`(1,
    1)`, moves the lower index to :math:`k`, for :math:`(0, 0)`, or ends the search with the
    indices :math:`k - 1` and :math:`k + 2`, for :math:`(0, 1)`, or :math:`k` and :math:`k + 1`,
    for :math:`(1, 0)`. The search also ends when the indices differ by at most :math:`3`.

    Args:
        decide (Callable): function that returns the bit :math:`B_{k}` of the index
            :math:`k`.
        ngrid (int): last index :math:`G` of the grid.

    Returns:
        tuple: lower and upper indices.

    References:
        1. L. Lin and Y. Tong, *Near-optimal ground state preparation*, `Quantum 4, 372
        (2020) <https://doi.org/10.22331/q-2020-12-14-372>`_.
    """
    lower, upper = 0, ngrid
    while upper - lower > 3:
        index = (lower + upper) // 2
        bits = (decide(index), decide(index + 1))
        if bits == (1, 1):
            upper = index + 1
        elif bits == (0, 0):
            lower = index
        elif bits == (0, 1):
            return index - 1, index + 2
        else:
            return index, index + 1

    return lower, upper
