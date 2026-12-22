import math
from collections.abc import Callable

from qibo import gates
from qibo.backends import Backend, _check_backend
from qibo.config import raise_error
from qibo.models.algorithms.qaa import FPQAA, _check_circuits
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


def ground_state_preparation(
    block_encoding: Circuit,
    alpha: float,
    nauxiliary: int,
    initial_state: Circuit,
    gamma: float,
    gap: float,
    epsilon: float,
    failure_probability: float,
    shift: float | None = None,
    method: str = "qae",
    backend: Backend = None,
) -> tuple[Circuit, int]:
    """Creates a circuit that prepares the ground state of a Hamiltonian.

    Let ``block_encoding`` block-encode :math:`H / \\alpha`, with :math:`H` Hermitian, ground
    state :math:`\\ket{\\psi_{0}}`, ground energy :math:`\\lambda_{0}`, first excited energy
    :math:`\\lambda_{1} \\geq \\lambda_{0} + \\Delta`, and :math:`m` auxiliary qubits, and let
    ``initial_state`` prepare a state :math:`\\ket{\\phi_{0}} = U_{I} \\ket{0}` with
    :math:`|\\braket{\\psi_{0} | \\phi_{0}}| \\geq \\gamma`.

    If ``shift`` is an energy :math:`\\mu` with :math:`\\lambda_{0} \\leq \\mu - \\Delta / 2` and
    :math:`\\mu + \\Delta / 2 \\leq \\lambda_{1}`, the circuit is that of Theorem 6 of Ref. [1]:
    :func:`qibo.models.FPQAA` of :math:`\\text{PROJ}(\\mu, \\Delta / (4 \\alpha), \\epsilon
    \\gamma) \\, (\\mathbb{1} \\otimes U_{I})`, where :math:`\\text{PROJ}` is the projector of
    :func:`qibo.models.spectral_projector`, its :math:`m + 3` auxiliary qubits flag success
    when they are all in :math:`\\ket{0}`, and the success probability is at least
    :math:`\\gamma^{2} (1 - \\epsilon / 2)^{2}`. Given success, the state
    :math:`\\ket{\\tilde{\\psi}_{0}}` of the system qubits satisfies
    :math:`|\\braket{\\psi_{0} | \\tilde{\\psi}_{0}}| \\geq 1 - \\epsilon`.

    If ``shift`` is ``None``, as in Corollary 9 of Ref. [1], the ground energy is first located
    by :func:`qibo.models.ground_energy_search` with precision :math:`\\Delta / 6`, in an
    interval :math:`(x_{L}, x_{U})` of length at most :math:`\\Delta / 2`. Then the circuit is
    that of Theorem 6 with :math:`\\mu = x_{U} + \\Delta / 4` and gap :math:`\\Delta / 2`, whose
    conditions follow from :math:`x_{L} < \\lambda_{0} < x_{U}` and
    :math:`\\lambda_{1} \\geq \\lambda_{0} + \\Delta`. Each of the search and the amplitude
    amplification fails with probability at most :math:`\\vartheta / 2`.

    In both cases, the probability that the auxiliary qubits of :math:`\\text{PROJ}` are not all
    in :math:`\\ket{0}`, in which case the state is discarded, is at most :math:`\\vartheta`
    or :math:`\\vartheta / 2`, respectively.

    Example:
        The ground state of :math:`Z / 2`, with :math:`Z` the Pauli-:math:`Z` matrix, is
        :math:`\\ket{1}`, its gap is :math:`1`, and its overlap with :math:`\\ket{+}` is
        :math:`1 / \\sqrt{2}`.

        .. testcode::

            from qibo import Circuit, gates, get_backend
            from qibo.models import block_encoding_circuit, ground_state_preparation

            backend = get_backend()

            block, alpha, nauxiliary = block_encoding_circuit(backend.matrices.Z / 2)
            initial_state = Circuit(1)
            initial_state.add(gates.H(0))

            circuit, nfilter = ground_state_preparation(
                block, alpha, nauxiliary, initial_state, 0.7, 1.0, 0.01, 0.01, shift=0.0
            )

            # system qubit after the auxiliary qubits, and the qubit of FPQAA last
            state = backend.reshape(circuit().state(), (2**nfilter, 2, 2))[0, :, 0]
            print(abs(state[1]) / float(backend.vector_norm(state)) >= 0.99)

        .. testoutput::

            True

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
        gap (float): lower bound :math:`\\Delta` of the spectral gap, in :math:`(0, 2 \\alpha]`.
        epsilon (float): infidelity :math:`\\epsilon` of the state, in :math:`(0, 1)`.
        failure_probability (float): probability :math:`\\vartheta` of failure, in
            :math:`(0, 1)`.
        shift (float, optional): energy :math:`\\mu`, in :math:`[-\\alpha, \\alpha]`, between
            the ground energy and the first excited energy. If ``None``, it is found with
            :func:`qibo.models.ground_energy_search`. Defaults to ``None``.
        method (str, optional): method of :func:`qibo.models.ground_energy_search`, if
            ``shift`` is ``None``. Defaults to ``"qae"``.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be
            used in the calculation. If ``None``, it uses the current backend.
            Defaults to ``None``.

    Returns:
        tuple: circuit, without measurements, and number :math:`m + 3` of its first qubits that
        flag success. The system qubits follow them, and the last qubit, the auxiliary qubit of
        :func:`qibo.models.FPQAA`, returns to :math:`\\ket{0}`.

    References:
        1. L. Lin and Y. Tong, *Near-optimal ground state preparation*, `Quantum 4, 372
        (2020) <https://doi.org/10.22331/q-2020-12-14-372>`_.
    """
    backend = _check_backend(backend)

    if alpha <= 0.0 or not 0.0 < gap <= 2 * alpha:
        raise_error(
            ValueError,
            f"``alpha`` must be positive and ``gap`` in (0, 2 alpha], but are {alpha} and "
            + f"{gap}.",
        )

    if not 0.0 < epsilon < 1.0:
        raise_error(ValueError, f"``epsilon`` must be in (0, 1), but is {epsilon}.")

    if not 0.0 < failure_probability < 1.0:
        raise_error(
            ValueError,
            f"``failure_probability`` must be in (0, 1), but is {failure_probability}.",
        )

    if shift is not None and not -alpha <= shift <= alpha:
        raise_error(
            ValueError, f"``shift`` must be in [-{alpha}, {alpha}], but is {shift}."
        )

    if shift is None:
        failure_probability /= 2
        _, upper = ground_energy_search(
            block_encoding,
            alpha,
            nauxiliary,
            initial_state,
            gamma,
            gap / 6,
            failure_probability,
            method=method,
            backend=backend,
        )
        shift, gap = upper + gap / 4, gap / 2

    return _amplified_projection(
        block_encoding,
        alpha,
        nauxiliary,
        initial_state,
        gamma,
        shift,
        gap * (alpha + abs(shift)) / (4 * alpha),
        epsilon * gamma,
        (gamma * (1 - epsilon / 2)) ** 2,
        failure_probability,
        backend,
    )


def low_energy_state_preparation(
    block_encoding: Circuit,
    alpha: float,
    nauxiliary: int,
    initial_state: Circuit,
    gamma: float,
    energy: float,
    delta: float,
    failure_probability: float,
    backend: Backend = None,
) -> tuple[Circuit, int]:
    """Creates a circuit that prepares a state with energy below a bound.

    Let ``block_encoding`` block-encode :math:`H / \\alpha`, with :math:`H` Hermitian and
    :math:`m` auxiliary qubits, and let ``initial_state`` prepare a state
    :math:`\\ket{\\phi_{0}} = U_{I} \\ket{0}` whose weight on the eigenstates of :math:`H` with
    energies at most :math:`\\mu - 3 \\delta` is at least :math:`\\gamma^{2}`. As in Sec. 6 of
    Ref. [1], which needs no spectral gap, the circuit is :func:`qibo.models.FPQAA` of
    :math:`\\text{PROJ}(\\mu - 2 \\delta, \\delta, \\epsilon') \\, (\\mathbb{1} \\otimes U_{I})`,
    where :math:`\\text{PROJ}` is the projector of :func:`qibo.models.spectral_projector`
    with a window of half-width :math:`\\delta` in energy, its :math:`m + 3` auxiliary qubits
    flag success when they are all in :math:`\\ket{0}`, and :math:`\\epsilon' = \\gamma^{2}
    \\delta / (4 \\alpha)`. Given success, the state :math:`\\ket{\\psi}` of the system qubits
    has energy :math:`\\bra{\\psi} H \\ket{\\psi} \\leq \\mu` if :math:`\\mu \\leq \\alpha`, and
    every state does if :math:`\\mu > \\alpha`. The probability that the auxiliary qubits are
    not all in :math:`\\ket{0}`, in which case the state is discarded, is at most
    :math:`\\vartheta`.

    Example:
        The energies of :math:`Z / 2`, with :math:`Z` the Pauli-:math:`Z` matrix, are
        :math:`\\pm 1 / 2`, and :math:`\\ket{+}` has weight :math:`1 / 2` on the lower one.

        .. testcode::

            from qibo import Circuit, gates, get_backend
            from qibo.models import block_encoding_circuit, low_energy_state_preparation

            backend = get_backend()

            block, alpha, nauxiliary = block_encoding_circuit(backend.matrices.Z / 2)
            initial_state = Circuit(1)
            initial_state.add(gates.H(0))

            circuit, nfilter = low_energy_state_preparation(
                block, alpha, nauxiliary, initial_state, 0.7, -0.2, 0.1, 0.01
            )

            # system qubit after the auxiliary qubits, and the qubit of FPQAA last
            state = backend.reshape(circuit().state(), (2**nfilter, 2, 2))[0, :, 0]
            state = state / backend.vector_norm(state)
            energy = (abs(state[0]) ** 2 - abs(state[1]) ** 2) / 2
            print(energy <= -0.2)

        .. testoutput::

            True

    Args:
        block_encoding (:class:`qibo.models.circuit.Circuit`): circuit that block-encodes
            :math:`H / \\alpha`, with its auxiliary qubits at the first qubits, *e.g.* from
            :func:`qibo.models.block_encoding_circuit`.
        alpha (float): normalization :math:`\\alpha > 0` of ``block_encoding``.
        nauxiliary (int): number :math:`m` of auxiliary qubits of ``block_encoding``.
        initial_state (:class:`qibo.models.circuit.Circuit`): circuit :math:`U_{I}` on the
            system qubits of ``block_encoding``, which cannot contain measurements.
        gamma (float): lower bound :math:`\\gamma` of the square root of the weight of
            :math:`\\ket{\\phi_{0}}` on the eigenstates with energies at most :math:`\\mu - 3
            \\delta`, in :math:`(0, 1]`.
        energy (float): upper bound :math:`\\mu` of the energy of the state.
        delta (float): half-width :math:`\\delta > 0` of the window of the projector, in
            energy, smaller than :math:`\\alpha + |\\mu - 2 \\delta|`.
        failure_probability (float): probability :math:`\\vartheta` of failure, in
            :math:`(0, 1)`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be
            used in the calculation. If ``None``, it uses the current backend.
            Defaults to ``None``.

    Returns:
        tuple: circuit, without measurements, and number :math:`m + 3` of its first qubits that
        flag success. The system qubits follow them, and the last qubit, the auxiliary qubit of
        :func:`qibo.models.FPQAA`, returns to :math:`\\ket{0}`.

    References:
        1. L. Lin and Y. Tong, *Near-optimal ground state preparation*, `Quantum 4, 372
        (2020) <https://doi.org/10.22331/q-2020-12-14-372>`_.
    """
    backend = _check_backend(backend)

    if alpha <= 0.0:
        raise_error(ValueError, f"``alpha`` must be positive, but is {alpha}.")

    if not 0.0 < delta < alpha + abs(energy - 2 * delta):
        raise_error(
            ValueError,
            f"``delta`` must be in (0, alpha + |energy - 2 delta|), but is {delta}.",
        )

    if not 0.0 < failure_probability < 1.0:
        raise_error(
            ValueError,
            f"``failure_probability`` must be in (0, 1), but is {failure_probability}.",
        )

    precision = gamma**2 * delta / (4 * alpha)

    return _amplified_projection(
        block_encoding,
        alpha,
        nauxiliary,
        initial_state,
        gamma,
        energy - 2 * delta,
        delta,
        precision,
        (gamma * (1 - precision / 2)) ** 2,
        failure_probability,
        backend,
    )


def _amplified_projection(
    block_encoding: Circuit,
    alpha: float,
    nauxiliary: int,
    initial_state: Circuit,
    gamma: float,
    shift: float,
    window: float,
    epsilon: float,
    probability: float,
    failure_probability: float,
    backend: Backend,
) -> tuple[Circuit, int]:
    """Creates the fixed-point amplitude amplification of a projection of an initial state.

    The amplified circuit is :math:`\\text{PROJ}(\\mu, w / (\\alpha + |\\mu|), \\epsilon) \\,
    (\\mathbb{1} \\otimes U_{I})`, where :math:`\\text{PROJ}` is the projector of
    :func:`qibo.models.spectral_projector`, whose window has half-width :math:`w` in energy,
    and the good states are those with its auxiliary qubits in :math:`\\ket{0}`.

    Args:
        block_encoding (:class:`qibo.models.circuit.Circuit`): circuit that block-encodes
            :math:`H / \\alpha`, with its auxiliary qubits at the first qubits.
        alpha (float): normalization :math:`\\alpha` of ``block_encoding``.
        nauxiliary (int): number of auxiliary qubits of ``block_encoding``.
        initial_state (:class:`qibo.models.circuit.Circuit`): circuit :math:`U_{I}` on the
            system qubits of ``block_encoding``.
        gamma (float): lower bound of the overlap of the initial state, in :math:`(0, 1]`.
        shift (float): energy :math:`\\mu` of the projector.
        window (float): half-width :math:`w` of the window of the projector, in energy.
        epsilon (float): precision of the projector.
        probability (float): lower bound of the probability of success before the
            amplification.
        failure_probability (float): bound of the probability of failure after the
            amplification, in :math:`(0, 1)`.
        backend (:class:`qibo.backends.abstract.Backend`): backend to be used in the
            calculation.

    Returns:
        tuple: circuit of :func:`qibo.models.FPQAA`, without measurements, and number of the
        auxiliary qubits of the projector.
    """
    nsystem = _check_circuits(initial_state=initial_state)

    if nsystem != block_encoding.nqubits - nauxiliary:
        raise_error(
            ValueError,
            "``initial_state`` must act on the "
            + f"{block_encoding.nqubits - nauxiliary} system qubits of ``block_encoding``, "
            + f"but acts on {nsystem}.",
        )

    if not 0.0 < gamma <= 1.0:
        raise_error(ValueError, f"``gamma`` must be in (0, 1], but is {gamma}.")

    projector, nfilter = spectral_projector(
        block_encoding,
        alpha,
        nauxiliary,
        shift,
        delta=window / (alpha + abs(shift)),
        epsilon=epsilon,
        backend=backend,
    )
    algorithm = Circuit(projector.nqubits)
    algorithm.add(initial_state.on_qubits(*range(nfilter, projector.nqubits)))
    algorithm.add(projector)

    # the oracle multiplies the states with the auxiliary qubits in |0> by -1
    oracle = Circuit(projector.nqubits)
    oracle.add(gates.X(qubit) for qubit in range(nfilter))
    oracle.add(gates.Z(nfilter - 1).controlled_by(*range(nfilter - 1)))
    oracle.add(gates.X(qubit) for qubit in range(nfilter))

    circuit = FPQAA(
        algorithm,
        oracle,
        float(backend.sqrt(failure_probability)),
        probability=probability,
        measure=False,
        backend=backend,
    )

    return circuit, nfilter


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
