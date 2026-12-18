import math

from qibo import gates
from qibo.config import raise_error
from qibo.models.algorithms.qaa import _check_circuits, amplification_operator
from qibo.models.algorithms.qpe import QPE
from qibo.models.circuit import Circuit


def QAE(
    algorithm: Circuit,
    oracle: Circuit,
    nqubits_counting: int,
    measure: bool = True,
    **kwargs,
) -> Circuit:
    """Creates a circuit that implements the canonical Quantum Amplitude Estimation.

    Given a circuit :math:`\\mathcal{A}`, which prepares the state
    :math:`|\\Psi\\rangle = \\mathcal{A}|0\\rangle` from the all-zero state :math:`|0\\rangle`, and
    an oracle that marks the "good" computational basis states, the circuit estimates the
    probability :math:`a = \\sin^{2}(\\theta_{a})` of measuring a good state in
    :math:`|\\Psi\\rangle`, where :math:`\\theta_{a} \\in [0, \\, \\pi / 2]`. It acts on
    :math:`t + n` qubits, with :math:`t` being the number of counting qubits and :math:`n` the
    number of qubits of :math:`\\mathcal{A}`, and it is composed of the following steps:

    1. :math:`\\mathcal{A}` on the last :math:`n` qubits of the circuit;
    2. the :func:`qibo.models.QPE` of the amplification operator :math:`\\mathbf{Q}` of
       :func:`qibo.models.amplification_operator`, with the :math:`t` first qubits as
       counting qubits.

    The state :math:`|\\Psi\\rangle` is a superposition of two eigenvectors of :math:`\\mathbf{Q}`,
    with eigenvalues :math:`e^{\\pm 2 i \\theta_{a}}`. Hence, if :math:`y` is the integer
    represented by the bitstring of the counting qubits, and :math:`M = 2^{t}`, then
    :math:`y / M` approximates :math:`\\theta_{a} / \\pi` or :math:`1 - \\theta_{a} / \\pi`, and
    the estimate of :math:`a` is :math:`\\tilde{a} = \\sin^{2}(\\pi y / M)`. The phase
    :math:`y / M` of the most probable outcome is given by
    :func:`qibo.quantum_info.estimate_phase`. With probability of at least
    :math:`8 / \\pi^{2}`,

    .. math::
        |\\tilde{a} - a| \\leq \\frac{2 \\pi \\sqrt{a (1 - a)}}{M} + \\frac{\\pi^{2}}{M^{2}} \\, .

    .. note::
        :math:`\\mathbf{Q}` is applied :math:`2^{t} - 1` times in total.

    Example:
        .. testcode::

            import math

            from qibo import Circuit, gates
            from qibo.models import QAE
            from qibo.quantum_info import estimate_phase

            # state cos(theta) |0> + sin(theta) |1> with theta = pi / 8, and good state |1>
            theta = math.pi / 8
            algorithm = Circuit(1)
            algorithm.add(gates.RY(0, theta=2 * theta))
            oracle = Circuit(1)
            oracle.add(gates.Z(0))

            # amplitude estimation with 3 counting qubits
            circuit = QAE(algorithm, oracle, 3)
            result = circuit(nshots=100)

            print(round(math.sin(math.pi * estimate_phase(result)) ** 2, 4))

        .. testoutput::

            0.1464

    Args:
        algorithm (:class:`qibo.models.circuit.Circuit`): circuit :math:`\\mathcal{A}`. It cannot
            contain measurements.
        oracle (:class:`qibo.models.circuit.Circuit`): circuit that multiplies the good states
            by :math:`-1`, *e.g.* a multi-controlled :class:`qibo.gates.Z` gate. It must act on
            the same number of qubits as ``algorithm``, and it cannot contain measurements.
        nqubits_counting (int): number of counting qubits :math:`t`, which sets the resolution
            :math:`2^{-t}` of the estimate of :math:`\\theta_{a} / \\pi`.
        measure (bool, optional): If ``True``, adds a measurement of the counting qubits at
            the end of the circuit. Defaults to ``True``.
        kwargs (dict, optional): Additional arguments used to initialize
            :class:`qibo.models.circuit.Circuit`, *e.g.* ``density_matrix=True``. For details,
            see the documentation of :class:`qibo.models.circuit.Circuit`.

    Returns:
        :class:`qibo.models.circuit.Circuit`: implementation of the Quantum Amplitude
        Estimation.

    References:
        1. G. Brassard, P. Høyer, M. Mosca, and A. Tapp, *Quantum Amplitude Amplification and
        Estimation*, `Contemporary Mathematics 305, 53 (2002)
        <https://doi.org/10.1090/conm/305/05215>`_.

        2. R. Cleve, A. Ekert, C. Macchiavello, and M. Mosca, *Quantum algorithms revisited*,
        `Proc. R. Soc. Lond. A 454, 339 (1998) <https://doi.org/10.1098/rspa.1998.0164>`_.
    """
    operator = amplification_operator(algorithm, oracle)

    circuit = Circuit(nqubits_counting + algorithm.nqubits, **kwargs)
    circuit.add(
        algorithm.on_qubits(
            *range(nqubits_counting, nqubits_counting + algorithm.nqubits)
        )
    )
    circuit.add(QPE(operator, nqubits_counting, measure=measure, **kwargs))

    return circuit


def BAE(
    algorithm: Circuit,
    nauxiliary: int,
    gamma0: float,
    gamma1: float,
    delta: float,
    method: str = "qae",
    measure: bool = True,
    **kwargs,
) -> tuple[Circuit, int]:
    """Creates a circuit that decides whether a success amplitude is below or above two thresholds.

    Let :math:`U` be the unitary of ``algorithm``, and let :math:`A = \\| (\\bra{0}^{\\otimes a}
    \\otimes \\mathbb{1}) \\, U \\ket{0} \\|` be the amplitude of success, *i.e.* of the
    first :math:`a` qubits in :math:`\\ket{0}`, with :math:`\\mathbb{1}` the identity.
    Given that either :math:`A < \\gamma_{0}` or :math:`A > \\gamma_{1}`, executing the circuit
    :math:`R` times and passing the outcomes to :func:`qibo.quantum_info.estimate_binary_amplitude`
    returns :math:`0` in the first case and :math:`1` in the second, with an error probability
    of at most :math:`\\delta`. This is Lemma 7 of Ref. [1], with :math:`\\Delta = \\gamma_{1} -
    \\gamma_{0}`.

    - ``method="qae"``: the circuit is :func:`qibo.models.QAE` with :math:`t = \\lceil
      \\log_{2}(4 \\pi / \\Delta) \\rceil` counting qubits, which estimates :math:`A` with
      error :math:`\\Delta / 4` with probability at least :math:`8 / \\pi^{2}`, and an oracle
      that multiplies the first register in :math:`\\ket{0}` by :math:`-1`. Each execution
      is a vote, and the decision is the majority. In total, :math:`U` and its inverse are
      applied :math:`O(\\log(1 / \\delta) / \\Delta)` times.
    - ``method="sampling"``: the circuit is :math:`U` followed by a measurement of the first
      :math:`a` qubits, and the decision compares the frequency of success with
      :math:`(\\gamma_{0}^{2} + \\gamma_{1}^{2}) / 2`. This is the classical hypothesis
      testing of Sec. 7 of Ref. [1], with :math:`R = O(\\log(1 / \\delta) / \\gamma_{1}^{2})`
      if :math:`\\gamma_{0} = \\gamma_{1} / 3`.

    In both cases, with :math:`\\tau` the threshold of the frequency and :math:`p` the
    probability of a success or a vote that is closest to it, :math:`R` is the smallest odd
    integer with :math:`R \\geq \\log(1 / \\delta) / D(\\tau \\| p)`, where :math:`D(\\tau \\| p)
    = \\tau \\log(\\tau / p) + (1 - \\tau) \\log((1 - \\tau) / (1 - p))` is the relative entropy
    of two Bernoulli distributions, by the Chernoff bound.

    Example:
        A rotation :math:`R_{Y}(\\theta)` gives the amplitude :math:`\\cos(\\theta / 2)` to
        :math:`\\ket{0}`, which is above :math:`0.7` for :math:`\\theta = 1`.

        .. testcode::

            from qibo import Circuit, gates
            from qibo.models import BAE
            from qibo.quantum_info import estimate_binary_amplitude

            algorithm = Circuit(1)
            algorithm.add(gates.RY(0, theta=1.0))

            for method in ("qae", "sampling"):
                circuit, nshots = BAE(
                    algorithm, 1, 0.5, 0.7, 1e-6, method=method
                )
                result = circuit(nshots=nshots)
                print(estimate_binary_amplitude(result, 0.5, 0.7, method=method))

        .. testoutput::

            1
            1

    Args:
        algorithm (:class:`qibo.models.circuit.Circuit`): circuit :math:`U`, which cannot
            contain measurements.
        nauxiliary (int): number :math:`a` of qubits of the first register, between one and
            the number of qubits of ``algorithm``, *e.g.* the number of auxiliary qubits of
            :func:`qibo.models.spectral_projector`.
        gamma0 (float): lower threshold :math:`\\gamma_{0}` of the amplitude, at least zero.
        gamma1 (float): upper threshold :math:`\\gamma_{1}`, larger than :math:`\\gamma_{0}`
            and at most one.
        delta (float): error probability :math:`\\delta`, in :math:`(0, 1)`.
        method (str, optional): ``"qae"`` for the amplitude estimation, or ``"sampling"``
            for the classical hypothesis testing. Defaults to ``"qae"``.
        measure (bool, optional): if ``True``, adds a measurement of the counting qubits, for
            ``method="qae"``, or of the first register, for ``method="sampling"``, at the end
            of the circuit. Defaults to ``True``.
        kwargs (dict, optional): additional arguments used to initialize
            :class:`qibo.models.circuit.Circuit`, *e.g.* ``density_matrix=True``. For details,
            see the documentation of :class:`qibo.models.circuit.Circuit`.

    Returns:
        tuple: circuit, and number of shots :math:`R` with which to execute it.

    References:
        1. L. Lin and Y. Tong, *Near-optimal ground state preparation*, `Quantum 4, 372
        (2020) <https://doi.org/10.22331/q-2020-12-14-372>`_.
    """
    nqubits = _check_circuits(algorithm=algorithm)

    if method not in ("qae", "sampling"):
        raise_error(
            ValueError, f"Unknown ``method`` {method}. Use 'qae' or 'sampling'."
        )

    if not 1 <= nauxiliary <= nqubits:
        raise_error(
            ValueError,
            f"``nauxiliary`` must be between 1 and {nqubits}, but is {nauxiliary}.",
        )

    if not 0.0 <= gamma0 < gamma1 <= 1.0:
        raise_error(
            ValueError,
            "``gamma0`` and ``gamma1`` must satisfy 0 <= gamma0 < gamma1 <= 1, "
            + f"but are {gamma0} and {gamma1}.",
        )

    if not 0.0 < delta < 1.0:
        raise_error(ValueError, f"``delta`` must be in (0, 1), but is {delta}.")

    if method == "qae":
        threshold = 0.5
        probabilities = (1 - 8 / math.pi**2, 8 / math.pi**2)
    else:
        threshold = (gamma0**2 + gamma1**2) / 2
        probabilities = (gamma0**2, gamma1**2)

    # Chernoff bound; a probability of zero or one cannot cross the threshold
    divergences = [
        threshold * math.log(threshold / probability)
        + (1 - threshold) * math.log((1 - threshold) / (1 - probability))
        for probability in probabilities
        if 0.0 < probability < 1.0
    ]
    nshots = 1
    if len(divergences) > 0:
        nshots = math.ceil(math.log(1 / delta) / min(divergences))
    nshots += 1 - nshots % 2

    if method == "qae":
        oracle = Circuit(nqubits, **kwargs)
        oracle.add(gates.X(qubit) for qubit in range(nauxiliary))
        oracle.add(gates.Z(nauxiliary - 1).controlled_by(*range(nauxiliary - 1)))
        oracle.add(gates.X(qubit) for qubit in range(nauxiliary))

        nqubits_counting = math.ceil(math.log2(4 * math.pi / (gamma1 - gamma0)))
        circuit = QAE(algorithm, oracle, nqubits_counting, measure=measure, **kwargs)

        return circuit, nshots

    circuit = Circuit(nqubits, **kwargs)
    circuit.add(algorithm)
    if measure:
        circuit.add(gates.M(*range(nauxiliary)))

    return circuit, nshots
