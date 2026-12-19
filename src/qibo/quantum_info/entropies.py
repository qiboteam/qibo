"""Submodule with entropy measures."""

import math

import numpy as np
from numpy.typing import ArrayLike

from qibo.backends import Backend, _check_backend
from qibo.config import PRECISION_TOL, raise_error
from qibo.quantum_info.linalg_operations import matrix_power, partial_trace
from qibo.quantum_info.metrics import impurity, purity


def shannon_entropy(
    prob_dist: ArrayLike, base: float = 2, backend: Backend = None
) -> float:
    """Calculate the Shannon entropy of a probability array :math:`\\mathbf{p}`,
    which is given by

    .. math::
        H(\\mathbf{p}) = - \\sum_{k = 0}^{d^{2} - 1} \\, p_{k} \\, \\log_{b}(p_{k}) \\, ,

    where :math:`d = \\text{dim}(\\mathcal{H})` is the dimension of the
    Hilbert space :math:`\\mathcal{H}`, :math:`b` is the log base (default 2),
    and :math:`0 \\log_{b}(0) \\equiv 0`.

    Args:
        prob_dist (ArrayLike): a probability array :math:`\\mathbf{p}`.
        base (float): the base of the log. Defaults to  :math:`2`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be used
            in the execution. If ``None``, it uses the current backend.
            Defaults to ``None``.

    Returns:
        float: Shannon entropy :math:`H(\\mathcal{p})`.
    """
    backend = _check_backend(backend)

    if isinstance(prob_dist, list):
        prob_dist = backend.cast(prob_dist, dtype=backend.float64)

    if base <= 0:
        raise_error(ValueError, "log base must be non-negative.")

    if len(prob_dist.shape) != 1:
        raise_error(
            TypeError,
            f"Probability array must have dims (k,) but it has {prob_dist.shape}.",
        )

    if len(prob_dist) == 0:
        raise_error(TypeError, "Empty array.")

    if any(prob_dist < 0) or any(prob_dist > 1.0):
        raise_error(
            ValueError,
            "All elements of the probability array must be between 0. and 1..",
        )

    total_sum = backend.sum(prob_dist)
    if backend.abs(total_sum - 1.0) > PRECISION_TOL:
        raise_error(ValueError, "Probability array must sum to 1.")

    log_prob = backend.where(
        prob_dist != 0, backend.log2(prob_dist) / math.log2(base), 0.0
    )

    shan_entropy = -backend.sum(prob_dist * log_prob)

    # absolute value if entropy == 0.0 to avoid returning -0.0
    shan_entropy = backend.abs(shan_entropy) if shan_entropy == 0.0 else shan_entropy

    return backend.real(shan_entropy)


def classical_relative_entropy(
    prob_dist_p: ArrayLike,
    prob_dist_q: ArrayLike,
    base: float = 2,
    backend: Backend = None,
) -> float:
    """Calculates the relative entropy between two discrete probability distributions.

    For probabilities :math:`\\mathbf{p}` and :math:`\\mathbf{q}`, it is defined as

    .. math::
        D(\\mathbf{p} \\, \\| \\, \\mathbf{q}) = \\sum_{x} \\, \\mathbf{p}(x) \\,
            \\log\\left( \\frac{\\mathbf{p}(x)}{\\mathbf{q}(x)} \\right) \\, .

    The classical relative entropy is also known as the `Kullback-Leibler (KL) divergence
    <https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence>`_.

    Args:
        prob_dist_p (ArrayLike): discrete probability distribution :math:`p`.
        prob_dist_q (ArrayLike): discrete probability distribution :math:`q`.
        base (float): the base of the log. Defaults to  :math:`2`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be
            used in the execution. If ``None``, it uses
            the current backend. Defaults to ``None``.

    Returns:
        float: Classical relative entropy between :math:`\\mathbf{p}` and :math:`\\mathbf{q}`.
    """
    backend = _check_backend(backend)
    prob_dist_p = backend.cast(prob_dist_p, dtype=backend.float64)
    prob_dist_q = backend.cast(prob_dist_q, dtype=backend.float64)

    if (len(prob_dist_p.shape) != 1) or (len(prob_dist_q.shape) != 1):
        raise_error(
            TypeError,
            "Probability arrays must have dims (k,) but have "
            + f"dims {prob_dist_p.shape} and {prob_dist_q.shape}.",
        )

    if (len(prob_dist_p) == 0) or (len(prob_dist_q) == 0):
        raise_error(TypeError, "At least one of the arrays is empty.")

    if base <= 0:
        raise_error(ValueError, "log base must be non-negative.")

    if (any(prob_dist_p < 0) or any(prob_dist_p > 1.0)) or (
        any(prob_dist_q < 0) or any(prob_dist_q > 1.0)
    ):
        raise_error(
            ValueError,
            "All elements of the probability array must be between 0. and 1..",
        )

    total_sum_p = backend.sum(prob_dist_p)
    total_sum_q = backend.sum(prob_dist_q)

    if backend.abs(total_sum_p - 1.0) > PRECISION_TOL:
        raise_error(ValueError, "First probability array must sum to 1.")

    if backend.abs(total_sum_q - 1.0) > PRECISION_TOL:
        raise_error(ValueError, "Second probability array must sum to 1.")

    entropy_p = -1 * shannon_entropy(prob_dist_p, base=base, backend=backend)

    log_prob_q = backend.where(
        prob_dist_q != 0.0, backend.log2(prob_dist_q) / math.log2(base), -np.inf
    )

    log_prob = backend.where(prob_dist_p != 0.0, log_prob_q, 0.0)

    relative = backend.sum(prob_dist_p * log_prob)

    return entropy_p - relative


def classical_mutual_information(
    prob_dist_joint: ArrayLike,
    prob_dist_p: ArrayLike,
    prob_dist_q: ArrayLike,
    base: float = 2,
    backend: Backend = None,
) -> float:
    """Calculates the classical mutual information of two random variables.

    Given two random variables :math:`(X, \\, Y)`, their mutual information is given by

    .. math::
        I(X, \\, Y) \\equiv H(p(x)) + H(q(y)) - H(p(x, \\, y)) \\, ,

    where :math:`p(x, \\, y)` is the joint probability distribution of :math:`(X, Y)`,
    :math:`p(x)` is the marginal probability distribution of :math:`X`,
    :math:`q(y)` is the marginal probability distribution of :math:`Y`,
    and :math:`H(\\cdot)` is the :func:`qibo.quantum_info.entropies.shannon_entropy`.

    Args:
        prob_dist_joint (ArrayLike): joint probability distribution :math:`p(x, \\, y)`.
        prob_dist_p (ArrayLike): marginal probability distribution :math:`p(x)`.
        prob_dist_q (ArrayLike): marginal probability distribution :math:`q(y)`.
        base (float): the base of the log. Defaults to  :math:`2`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be used
            in the execution. If ``None``, it uses the current backend.
            Defaults to ``None``.

    Returns:
        float: Mutual information :math:`I(X, \\, Y)`.
    """
    return (
        shannon_entropy(prob_dist_p, base, backend)
        + shannon_entropy(prob_dist_q, base, backend)
        - shannon_entropy(prob_dist_joint, base, backend)
    )


def classical_renyi_entropy(
    prob_dist: ArrayLike, alpha: float, base: float = 2, backend: Backend = None
) -> float:
    """Calculates the classical Rényi entropy :math:`H_{\\alpha}` of a discrete probability
    distribution.

    For :math:`\\alpha \\in (0, \\, 1) \\cup (1, \\, \\infty)` and probability distribution
    :math:`\\mathbf{p}`, the classical Rényi entropy is defined as

    .. math::
        H_{\\alpha}(\\mathbf{p}) = \\frac{1}{1 - \\alpha} \\, \\log\\left( \\sum_{x}
            \\, \\mathbf{p}^{\\alpha}(x) \\right) \\, .

    A special case is the limit :math:`\\alpha \\to 1`, in which the classical Rényi entropy
    coincides with the :func:`qibo.quantum_info.entropies.shannon_entropy`.

    Another special case is the limit :math:`\\alpha \\to 0`, where the function is
    reduced to :math:`\\log\\left(|\\mathbf{p}|\\right)`, with :math:`|\\mathbf{p}|`
    being the support of :math:`\\mathbf{p}`.
    This is known as the `Hartley entropy <https://en.wikipedia.org/wiki/Hartley_function>`_
    (also known as *Hartley function* or *max-entropy*).

    In the limit :math:`\\alpha \\to \\infty`, the function reduces to
    :math:`-\\log(\\max_{x}(\\mathbf{p}(x)))`, which is called the
    `min-entropy <https://en.wikipedia.org/wiki/Min-entropy>`_.

    Args:
        prob_dist (ArrayLike): discrete probability distribution.
        alpha (float or int): order of the Rényi entropy.
        base (float): the base of the log. Defaults to  :math:`2`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be
            used in the execution. If ``None``, it uses
            the current backend. Defaults to ``None``.

    Returns:
        float: Classical Rényi entropy :math:`H_{\\alpha}`.
    """
    backend = _check_backend(backend)
    prob_dist = backend.cast(prob_dist, dtype=backend.float64)

    if not isinstance(alpha, (float, int)):
        raise_error(
            TypeError, f"alpha must be type float, but it is type {type(alpha)}."
        )

    if alpha < 0.0:
        raise_error(ValueError, "alpha must a non-negative float.")

    if base <= 0:
        raise_error(ValueError, "log base must be non-negative.")

    if len(prob_dist.shape) != 1:
        raise_error(
            TypeError,
            f"Probability array must have dims (k,) but it has {prob_dist.shape}.",
        )

    if len(prob_dist) == 0:
        raise_error(TypeError, "Empty array.")

    if any(prob_dist < 0) or any(prob_dist > 1.0):
        raise_error(
            ValueError,
            "All elements of the probability array must be between 0. and 1..",
        )

    total_sum = backend.sum(prob_dist)

    if backend.abs(total_sum - 1.0) > PRECISION_TOL:
        raise_error(ValueError, "Probability array must sum to 1.")

    if alpha == 0.0:
        return backend.log2(len(prob_dist)) / math.log2(base)

    if alpha == 1.0:
        return shannon_entropy(prob_dist, base=base, backend=backend)

    if alpha == np.inf:
        return -1 * backend.log2(max(prob_dist)) / math.log2(base)

    total_sum = backend.sum(prob_dist**alpha)

    renyi_ent = (1 / (1 - alpha)) * backend.log2(total_sum) / math.log2(base)

    return renyi_ent


def classical_relative_renyi_entropy(
    prob_dist_p: ArrayLike,
    prob_dist_q: ArrayLike,
    alpha: float,
    base: float = 2,
    backend: Backend = None,
) -> float:
    """Calculates the classical relative Rényi entropy between two discrete probability
    distributions.

    This function is also known as
    `Rényi divergence <https://en.wikipedia.org/wiki/R%C3%A9nyi_entropy#R%C3%A9nyi_divergence>`_.

    For :math:`\\alpha \\in (0, \\, 1) \\cup (1, \\, \\infty)` and probability distributions
    :math:`\\mathbf{p}` and :math:`\\mathbf{q}`, the classical relative Rényi entropy is defined as

    .. math::
        H_{\\alpha}(\\mathbf{p} \\, \\| \\, \\mathbf{q}) = \\frac{1}{\\alpha - 1} \\,
            \\log\\left( \\sum_{x} \\, \\frac{\\mathbf{p}^{\\alpha}(x)}
            {\\mathbf{q}^{\\alpha - 1}(x)} \\right) \\, .

    A special case is the limit :math:`\\alpha \\to 1`, in which the classical Rényi divergence
    coincides with the :func:`qibo.quantum_info.entropies.classical_relative_entropy`.

    Another special case is the limit :math:`\\alpha \\to 1/2`, where the function is
    reduced to :math:`-2 \\log\\left(\\sum_{x} \\, \\sqrt{\\mathbf{p}(x) \\,
    \\mathbf{q}(x)} \\right)`. The sum inside the :math:`\\log` is known as the
    `Bhattacharyya coefficient <https://en.wikipedia.org/wiki/Bhattacharyya_distance>`_.

    In the limit :math:`\\alpha \\to \\infty`, the function reduces to
    :math:`\\log(\\max_{x}(\\mathbf{p}(x) \\, \\mathbf{q}(x))`.

    Args:
        prob_dist_p (ArrayLike): discrete probability distribution :math:`p`.
        prob_dist_q (ArrayLike): discrete probability distribution :math:`q`.
        alpha (float or int): order of the Rényi entropy.
        base (float): the base of the log. Defaults to  :math:`2`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be
            used in the execution. If ``None``, it uses
            the current backend. Defaults to ``None``.

    Returns:
        float: Classical relative Rényi entropy
        :math:`H_{\\alpha}(\\mathbf{p} \\, \\| \\, \\mathbf{q})`.
    """
    backend = _check_backend(backend)
    prob_dist_p = backend.cast(prob_dist_p, dtype=backend.float64)
    prob_dist_q = backend.cast(prob_dist_q, dtype=backend.float64)

    if (len(prob_dist_p.shape) != 1) or (len(prob_dist_q.shape) != 1):
        raise_error(
            TypeError,
            "Probability arrays must have dims (k,) but have "
            + f"dims {prob_dist_p.shape} and {prob_dist_q.shape}.",
        )

    if (len(prob_dist_p) == 0) or (len(prob_dist_q) == 0):
        raise_error(TypeError, "At least one of the arrays is empty.")

    if not isinstance(alpha, (float, int)):
        raise_error(
            TypeError, f"alpha must be type float, but it is type {type(alpha)}."
        )

    if alpha < 0.0:
        raise_error(ValueError, "alpha must a non-negative float.")

    if base <= 0:
        raise_error(ValueError, "log base must be non-negative.")

    if (any(prob_dist_p < 0) or any(prob_dist_p > 1.0)) or (
        any(prob_dist_q < 0) or any(prob_dist_q > 1.0)
    ):
        raise_error(
            ValueError,
            "All elements of the probability array must be between 0. and 1..",
        )

    total_sum_p = backend.sum(prob_dist_p)
    total_sum_q = backend.sum(prob_dist_q)

    if backend.abs(total_sum_p - 1.0) > PRECISION_TOL:
        raise_error(ValueError, "First probability array must sum to 1.")

    if backend.abs(total_sum_q - 1.0) > PRECISION_TOL:
        raise_error(ValueError, "Second probability array must sum to 1.")

    if alpha == 0.5:
        total_sum = backend.sqrt(prob_dist_p * prob_dist_q)
        total_sum = backend.sum(total_sum)

        return -2 * backend.log2(total_sum) / math.log2(base)

    if alpha == 1.0:
        return classical_relative_entropy(
            prob_dist_p, prob_dist_q, base=base, backend=backend
        )

    if alpha == np.inf:
        return backend.log2(max(prob_dist_p / prob_dist_q)) / math.log2(base)

    prob_p = prob_dist_p**alpha
    prob_q = prob_dist_q ** (1 - alpha)

    total_sum = backend.sum(prob_p * prob_q)

    return (1 / (alpha - 1)) * backend.log2(total_sum) / math.log2(base)


def classical_tsallis_entropy(
    prob_dist: ArrayLike, alpha: float, base: float = 2, backend: Backend = None
) -> float:
    """Calculates the classical Tsallis entropy for a discrete probability distribution.

    This is defined as

    .. math::
        S_{\\alpha}(\\mathbf{p}) = \\frac{1}{\\alpha - 1} \\,
            \\left(1 - \\sum_{x} \\, \\mathbf{p}^{\\alpha}(x) \\right)

    Args:
        prob_dist (ArrayLike): discrete probability distribution.
        alpha (float or int): entropic index.
        base (float): the base of the log. Used when ``alpha=1.0``.
            Defaults to  :math:`2`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be
            used in the execution. If ``None``, it uses
            the current backend. Defaults to ``None``.

    Returns:
        float: Classical Tsallis entropy :math:`S_{\\alpha}(\\mathbf{p})`.
    """
    backend = _check_backend(backend)

    if isinstance(prob_dist, list):
        prob_dist = backend.cast(prob_dist, dtype=backend.float64)

    if not isinstance(alpha, (float, int)):
        raise_error(
            TypeError, f"alpha must be type float, but it is type {type(alpha)}."
        )

    if alpha < 0.0:
        raise_error(ValueError, "alpha must a non-negative float.")

    if base <= 0:
        raise_error(ValueError, "log base must be non-negative.")

    if len(prob_dist.shape) != 1:
        raise_error(
            TypeError,
            f"Probability array must have dims (k,) but it has {prob_dist.shape}.",
        )

    if len(prob_dist) == 0:
        raise_error(TypeError, "Empty array.")

    if any(prob_dist < 0) or any(prob_dist > 1.0):
        raise_error(
            ValueError,
            "All elements of the probability array must be between 0. and 1..",
        )

    total_sum = backend.sum(prob_dist)

    if backend.abs(total_sum - 1.0) > PRECISION_TOL:
        raise_error(ValueError, "Probability array must sum to 1.")

    if alpha == 1.0:
        return shannon_entropy(prob_dist, base=base, backend=backend)

    total_sum = prob_dist**alpha
    total_sum = backend.sum(total_sum)

    return (1 / (alpha - 1)) * (1 - total_sum)


def classical_relative_tsallis_entropy(
    prob_dist_p: ArrayLike,
    prob_dist_q: ArrayLike,
    alpha: float,
    base: float = 2,
    backend: Backend = None,
) -> float:
    """Calculate the classical relative Tsallis entropy between two discrete probability
    distributions.

    Given a discrete random variable :math:`\\chi` that has values :math:`x` in the set
    :math:`\\mathcal{X}` with probability :math:`\\mathrm{p}(x)` and a discrete random variable
    :math:`\\upsilon` that has the values :math:`x` in the same set :math:`\\mathcal{X}` with
    probability :math:`\\mathrm{q}(x)`, their relative Tsallis entropy is given by

    .. math::
        D_{\\alpha}^{\\text{ts}}(\\chi \\, \\| \\, \\upsilon) = \\sum_{x \\in \\mathcal{X}} \\,
            \\mathrm{p}^{\\alpha}(x) \\, \\ln_{\\alpha}
            \\left( \\frac{\\mathrm{p}(x)}{\\mathrm{q}(x)} \\right) \\, ,

    where :math:`\\ln_{\\alpha}(x) \\equiv \\frac{x^{1 - \\alpha} - 1}{1 - \\alpha}`
    is the so-called :math:`\\alpha`-logarithm. When :math:`\\alpha = 1`, it reduces to
    :class:`qibo.quantum_info.entropies.classical_relative_entropy`.

    Args:
        prob_dist_p (ArrayLike): discrete probability distribution :math:`p`.
        prob_dist_q (ArrayLike): discrete probability distribution :math:`q`.
        alpha (float): entropic index.
        base (float): the base of the log used when :math:`\\alpha = 1`. Defaults to :math:`2`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be
            used in the execution. If ``None``, it uses
            the current backend. Defaults to ``None``.

    Returns:
        float: Tsallis relative entropy :math:`D_{\\alpha}^{\\text{ts}}`.
    """
    if alpha == 1.0:
        return classical_relative_entropy(prob_dist_p, prob_dist_q, base, backend)

    backend = _check_backend(backend)

    if isinstance(prob_dist_p, list):
        prob_dist_p = backend.cast(prob_dist_p, dtype=backend.float64)

    if isinstance(prob_dist_q, list):
        prob_dist_q = backend.cast(prob_dist_q, dtype=backend.float64)

    element_wise = prob_dist_p**alpha
    element_wise = element_wise * _q_logarithm(prob_dist_p / prob_dist_q, alpha)

    return backend.sum(element_wise)


def von_neumann_entropy(
    state: ArrayLike,
    base: float = 2,
    return_spectrum: bool = False,
    backend: Backend = None,
) -> float:
    """Calculate the von-Neumann entropy :math:`S(\\rho)` of a quantum ``state`` :math:`\\rho`.

    It is given by

    .. math::
        S(\\rho) = - \\text{tr}\\left(\\rho \\, \\log(\\rho)\\right)

    Args:
        state (ArrayLike): statevector or density matrix.
        base (float, optional): the base of the log. Defaults to :math:`2`.
        return_spectrum: if ``True``, returns ``entropy`` and
            :math:`-\\log_{\\textup{b}}(\\textup{eigenvalues})`, where :math:`b` is ``base``.
            If ``False``, returns only ``entropy``. Default is ``False``.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be used
            in the execution. If ``None``, it uses
            the current backend. Defaults to ``None``.

    Returns:
        float: The von-Neumann entropy :math:`S` of ``state`` :math:`\\rho`.
    """
    backend = _check_backend(backend)

    if len(state.shape) not in (1, 2) or (
        len(state.shape) == 2 and state.shape[0] != state.shape[1]
    ):
        raise_error(
            TypeError,
            f"state must have dims either (k,) or (k,k), but have dims {state.shape}.",
        )

    if base <= 0.0 or base == 1.0:
        raise_error(ValueError, "log base must be positive and not equal to 1.")

    threshold = purity(state, backend=backend) - 1.0
    threshold = backend.cast(threshold, dtype=backend.float64)
    if backend.abs(threshold) < PRECISION_TOL:
        if return_spectrum:
            return 0.0, backend.cast([0.0], dtype=backend.float64)

        return 0.0

    eigenvalues = backend.eigenvalues(state)

    log_prob = backend.where(
        backend.real(eigenvalues) > 0.0,
        backend.log2(eigenvalues) / math.log2(base),
        0.0,
    )
    log_prob = backend.cast(log_prob, dtype=log_prob.dtype)

    ent = -backend.sum(eigenvalues * log_prob)

    if return_spectrum:
        return ent, -log_prob

    return ent


def relative_von_neumann_entropy(
    state: ArrayLike,
    target: ArrayLike,
    base: float = 2,
    backend: Backend = None,
) -> float:
    """Calculates the relative von Neumann entropy  between two quantum states.

    Also known as *quantum relative entropy*, :math:`S(\\rho \\, \\| \\, \\sigma)` is given by

    .. math::
        S(\\rho \\, \\| \\, \\sigma) = \\text{tr}\\left(\\rho \\, \\log(\\rho)\\right)
            - \\text{tr}\\left(\\rho \\, \\log(\\sigma)\\right)

    where ``state`` :math:`\\rho` and ``target`` :math:`\\sigma` are two quantum states.

    Args:
        state (ArrayLike): statevector or density matrix :math:`\\rho`.
        target (ArrayLike): statevector or density matrix :math:`\\sigma`.
        base (float, optional): the base of the log. Defaults to :math:`2`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be used
            in the execution. If ``None``, it uses
            the current backend. Defaults to ``None``.

    Returns:
        float: Relative von-Neumann entropy :math:`S(\\rho \\, \\| \\, \\sigma)`.
    """
    backend = _check_backend(backend)
    state = backend.cast(state)
    target = backend.cast(target)

    if (
        (len(state.shape) >= 3)
        or (len(state) == 0)
        or (len(state.shape) == 2 and state.shape[0] != state.shape[1])
    ):
        raise_error(
            TypeError,
            f"state must have dims either (k,) or (k,k), but have dims {state.shape}.",
        )

    if (
        (len(target.shape) >= 3)
        or (len(target) == 0)
        or (len(target.shape) == 2 and target.shape[0] != target.shape[1])
    ):
        raise_error(
            TypeError,
            f"target must have dims either (k,) or (k,k), but have dims {target.shape}.",
        )

    if base <= 0.0 or base == 1.0:
        raise_error(ValueError, "log base must be positive and not equal to 1.")

    threshold_state = backend.cast(
        purity(state, backend=backend) - 1.0, dtype=backend.float64
    )
    threshold_target = backend.cast(
        purity(target, backend=backend) - 1.0, dtype=backend.float64
    )
    if (
        backend.abs(threshold_state) <= PRECISION_TOL
        and backend.abs(threshold_target) <= PRECISION_TOL
    ):
        return 0.0

    if len(state.shape) == 1:
        state = backend.outer(state, backend.conj(state.T))

    if len(target.shape) == 1:
        target = backend.outer(target, backend.conj(target.T))

    eigs_state = backend.eigenvalues(state)
    eigs_target = backend.eigenvalues(target)

    logs_state = backend.where(
        backend.real(eigs_state) > 0.0,
        backend.log2(eigs_state) / math.log2(base),
        0.0,
    )

    relative = backend.where(
        backend.real(eigs_target) > 0.0,
        backend.log2(eigs_target) / math.log2(base),
        0.0,
    )
    relative = -backend.sum(eigs_state * relative)
    relative -= backend.sum(eigs_state * logs_state)

    return backend.real(relative)


def mutual_information(
    state: ArrayLike,
    partition: list[int] | tuple[int, ...],
    base: float = 2,
    backend: Backend = None,
) -> float:
    """Calculates the mutual information of a bipartite state.

    Given a qubit ``partition`` :math:`A`, the mutual information
    of state :math:`\\rho` is given by

    .. math::
        I(\\rho) \\equiv S(\\rho_{A}) + S(\\rho_{B}) - S(\\rho) \\, ,

    where :math:`B` is the remaining qubits that are not in partition :math:`A`,
    and :math:`S(\\cdot)` is the :func:`qibo.quantum_info.von_neumann_entropy`.

    Args:
        state (ArrayLike): statevector or density matrix.
        partition (Union[List[int], Tuple[int]]): indices of qubits in partition :math:`A`.
        base (float, optional): the base of the log. Defaults to :math:`2`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be used
            in the execution. If ``None``, it uses
            the current backend. Defaults to ``None``.

    Returns:
        float: Mutual information :math:`I(\\rho)` of ``state`` :math:`\\rho`.
    """
    backend = _check_backend(backend)
    nqubits = math.log2(len(state))

    if not nqubits.is_integer():
        raise_error(ValueError, "dimensions of ``state`` must be a power of 2.")

    partition_b = set(range(int(nqubits))) ^ set(partition)

    state_a = partial_trace(state, partition_b, backend)
    state_b = partial_trace(state, partition, backend)

    return backend.real(
        von_neumann_entropy(state_a, base, False, backend)
        + von_neumann_entropy(state_b, base, False, backend)
        - von_neumann_entropy(state, base, False, backend)
    )


def renyi_entropy(
    state: ArrayLike, alpha: float, base: float = 2, backend: Backend = None
) -> float:
    """Calculates the Rényi entropy :math:`H_{\\alpha}` of a quantum state :math:`\\rho`.

    For :math:`\\alpha \\in (0, \\, 1) \\cup (1, \\, \\infty)`, the Rényi entropy is defined as

    .. math::
        H_{\\alpha}(\\rho) = \\frac{1}{1 - \\alpha} \\, \\log\\left( \\rho^{\\alpha} \\right) \\, .

    A special case is the limit :math:`\\alpha \\to 1`, in which the Rényi entropy
    coincides with the :func:`qibo.quantum_info.entropies.entropy`.

    Another special case is the limit :math:`\\alpha \\to 0`, where the function is
    reduced to :math:`\\log\\left(d\\right)`, with :math:`d = 2^{n}`
    being the dimension of the Hilbert space in which ``state`` :math:`\\rho` lives in.
    This is known as the `Hartley entropy <https://en.wikipedia.org/wiki/Hartley_function>`_
    (also known as *Hartley function* or *max-entropy*).

    In the limit :math:`\\alpha \\to \\infty`, the function reduces to
    :math:`-\\log(\\|\\rho\\|_{\\infty})`, with :math:`\\|\\cdot\\|_{\\infty}`
    being the `spectral norm <https://en.wikipedia.org/wiki/Matrix_norm#Matrix_norms_induced_by_vector_p-norms>`_.
    This is known as the `min-entropy <https://en.wikipedia.org/wiki/Min-entropy>`_.

    Args:
        state (ArrayLike): statevector or density matrix.
        alpha (float or int): order of the Rényi entropy.
        base (float): the base of the log. Defaults to  :math:`2`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be
            used in the execution. If ``None``, it uses
            the current backend. Defaults to ``None``.

    Returns:
        float: Rényi entropy :math:`H_{\\alpha}`.
    """
    backend = _check_backend(backend)

    if (
        (len(state.shape) >= 3)
        or (len(state) == 0)
        or (len(state.shape) == 2 and state.shape[0] != state.shape[1])
    ):
        raise_error(
            TypeError,
            f"state must have dims either (k,) or (k,k), but have dims {state.shape}.",
        )

    if not isinstance(alpha, (float, int)):
        raise_error(
            TypeError, f"alpha must be type float, but it is type {type(alpha)}."
        )

    if alpha < 0.0:
        raise_error(ValueError, "alpha must a non-negative float.")

    if base <= 0.0 or base == 1.0:
        raise_error(ValueError, "log base must be positive and not equal to 1.")

    if abs(purity(state, backend=backend) - 1.0) < PRECISION_TOL:
        return 0.0

    if alpha == 0.0:
        return math.log2(len(state)) / math.log2(base)

    if alpha == 1.0:
        return von_neumann_entropy(state, base=base, backend=backend)

    if alpha == np.inf:
        return -1 * backend.log2(backend.matrix_norm(state, order=2)) / math.log2(base)

    log = backend.log2(backend.trace(matrix_power(state, alpha, backend=backend)))

    return (1 / (1 - alpha)) * log / math.log2(base)


def relative_renyi_entropy(
    state: ArrayLike,
    target: ArrayLike,
    alpha: float,
    base: float = 2,
    backend: Backend = None,
) -> float:
    """Calculates the relative Rényi entropy between two quantum states.

    For :math:`\\alpha \\in (0, \\, 1) \\cup (1, \\, \\infty)` and quantum states
    :math:`\\rho` and :math:`\\sigma`, the relative Rényi entropy is defined as

    .. math::
        H_{\\alpha}(\\rho \\, \\| \\, \\sigma) = \\frac{1}{\\alpha - 1} \\,
            \\log\\left( \\textup{tr}\\left( \\rho^{\\alpha} \\,
            \\sigma^{1 - \\alpha} \\right) \\right) \\, .

    A special case is the limit :math:`\\alpha \\to 1`, in which the Rényi entropy
    coincides with the :func:`qibo.quantum_info.entropies.relative_von_neumann_entropy`.

    In the limit :math:`\\alpha \\to \\infty`, the function reduces to
    :math:`-2 \\, \\log(\\|\\sqrt{\\rho} \\, \\sqrt{\\sigma}\\|_{1})`,
    with :math:`\\|\\cdot\\|_{1}` being the
    `Schatten 1-norm <https://en.wikipedia.org/wiki/Matrix_norm#Schatten_norms>`_.
    This is known as the `min-relative entropy <https://arxiv.org/abs/1310.7178>`_.

    .. note::
        Function raises ``NotImplementedError`` when ``target`` :math:`\\sigma`
        is a pure state and :math:`\\alpha > 1`. This is due to the fact that
        it is not possible to calculate :math:`\\sigma^{1 - \\alpha}` when
        :math:`\\alpha > 1` and :math:`\\sigma` is a projector, i.e. a singular matrix.

    Args:
        state (ArrayLike): statevector or density matrix :math:`\\rho`.
        target (ArrayLike): statevector or density matrix :math:`\\sigma`.
        alpha (float or int): order of the Rényi entropy.
        base (float): the base of the log. Defaults to  :math:`2`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be
            used in the execution. If ``None``, it uses
            the current backend. Defaults to ``None``.

    Returns:
        float: Relative Rényi entropy :math:`H_{\\alpha}(\\rho \\, \\| \\, \\sigma)`.
    """
    backend = _check_backend(backend)
    state = backend.cast(state)
    target = backend.cast(target)
    if (
        (len(state.shape) >= 3)
        or (len(state) == 0)
        or (len(state.shape) == 2 and state.shape[0] != state.shape[1])
    ):
        raise_error(
            TypeError,
            f"state must have dims either (k,) or (k,k), but have dims {state.shape}.",
        )

    if (
        (len(target.shape) >= 3)
        or (len(target) == 0)
        or (len(target.shape) == 2 and target.shape[0] != target.shape[1])
    ):
        raise_error(
            TypeError,
            f"target must have dims either (k,) or (k,k), but have dims {target.shape}.",
        )

    if not isinstance(alpha, (float, int)):
        raise_error(
            TypeError, f"alpha must be type float, but it is type {type(alpha)}."
        )

    if alpha < 0.0:
        raise_error(ValueError, "alpha must a non-negative float.")

    if base <= 0.0 or base == 1.0:
        raise_error(ValueError, "log base must be positive and not equal to 1.")

    purity_target = purity(target, backend=backend)
    if (
        abs(purity(state, backend=backend) - 1.0) < PRECISION_TOL
        and abs(purity_target - 1) < PRECISION_TOL
    ):
        return 0.0

    if alpha > 1.0 and abs(purity_target - 1) < PRECISION_TOL:
        raise_error(
            NotImplementedError,
            "It is not possible to invert a singular matrix. ``target`` is a pure state and alpha > 1.",
        )

    if len(state.shape) == 1:
        state = backend.outer(state, backend.conj(state))

    if len(target.shape) == 1:
        target = backend.outer(target, backend.conj(target))

    if alpha == 1.0:
        return relative_von_neumann_entropy(state, target, base, backend=backend)

    if alpha == np.inf:
        new_state = matrix_power(state, 0.5, backend=backend)
        new_target = matrix_power(target, 0.5, backend=backend)

        log = backend.log2(backend.matrix_norm(new_state @ new_target, order=1))

        return -2 * log / math.log2(base)

    log = matrix_power(state, alpha, backend=backend)
    log = log @ matrix_power(target, 1 - alpha, backend=backend)
    log = backend.log2(backend.trace(log))

    return (1 / (alpha - 1)) * log / math.log2(base)


def tsallis_entropy(
    state: ArrayLike, alpha: float, base: float = 2, backend: Backend = None
) -> float:
    """Calculates the Tsallis entropy of a quantum state.

    .. math::
        S_{\\alpha}(\\rho) = \\frac{1}{1 - \\alpha} \\,
            \\left( \\text{tr}(\\rho^{\\alpha}) - 1 \\right)

    When :math:`\\alpha = 1`, the functions defaults to
    :func:`qibo.quantum_info.entropies.entropy`.

    Args:
        state (ArrayLike): statevector or density matrix.
        alpha (float or int): entropic index.
        base (float, optional): the base of the log. Used when ``alpha=1.0``.
            Defaults to :math:`2`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be used
            in the execution. If ``None``, it uses
            the current backend. Defaults to ``None``.

    Returns:
        float: Tsallis entropy :math:`S_{\\alpha}(\\rho)`.
    """
    backend = _check_backend(backend)

    if (
        (len(state.shape) >= 3)
        or (len(state) == 0)
        or (len(state.shape) == 2 and state.shape[0] != state.shape[1])
    ):
        raise_error(
            TypeError,
            f"state must have dims either (k,) or (k,k), but have dims {state.shape}.",
        )

    if not isinstance(alpha, (float, int)):
        raise_error(
            TypeError, f"alpha must be type float, but it is type {type(alpha)}."
        )

    if alpha < 0.0:
        raise_error(ValueError, "alpha must a non-negative float.")

    if base <= 0.0 or base == 1.0:
        raise_error(ValueError, "log base must be positive and not equal to 1.")

    if abs(purity(state, backend=backend) - 1.0) < PRECISION_TOL:
        return 0.0

    if alpha == 1.0:
        return von_neumann_entropy(state, base=base, backend=backend)

    return (1 / (1 - alpha)) * (
        backend.trace(matrix_power(state, alpha, backend=backend)) - 1
    )


def relative_tsallis_entropy(
    state: ArrayLike,
    target: ArrayLike,
    alpha: float,
    base: float = 2,
    backend: Backend = None,
) -> float:
    """Calculate the relative Tsallis entropy between two quantum states.

    For :math:`\\alpha \\in [0, \\, 2]` and quantum states :math:`\\rho` and
    :math:`\\sigma`, the relative Tsallis entropy is defined as

    .. math::
        \\Delta_{\\alpha}^{\\text{ts}}(\\rho, \\, \\sigma) = \\frac{1 -
            \\text{tr}\\left(\\rho^{\\alpha} \\, \\sigma^{1 - \\alpha}\\right)}{1 - \\alpha} \\, .

    A special case is the limit :math:`\\alpha \\to 1`, in which the Tsallis entropy
    coincides with the :func:`qibo.quantum_info.entropies.relative_von_neumann_entropy`.

    Args:
        state (ArrayLike): statevector or density matrix :math:`\\rho`.
        target (ArrayLike): statevector or density matrix :math:`\\sigma`.
        alpha (float or int): entropic index :math:`\\alpha \\in [0, \\, 2]`.
        base (float, optional): the base of the log used when :math:`\\alpha = 1`.
            Defaults to :math:`2`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be used
            in the execution. If ``None``, it uses
            :class:`qibo.backends.GlobalBackend`. Defaults to ``None``.

    Returns:
        float: Relative Tsallis entropy :math:`\\Delta_{\\alpha}^{\\text{ts}}`.

    References:
        1. S. Abe, *Nonadditive generalization of the quantum Kullback-Leibler
        divergence for measuring the degree of purification*,
        `Phys. Rev. A 68, 032302 <https://doi.org/10.1103/PhysRevA.68.032302>`_.

        2. S. Furuichi, K. Yanagi, and K. Kuriyama,
        *Fundamental properties of Tsallis relative entropy*,
        `J. Math. Phys., Vol. 45, Issue 12, pp. 4868-4877 (2004)
        <https://doi.org/10.1063/1.1805729>`_ .
    """
    if alpha == 1.0:
        return relative_von_neumann_entropy(state, target, base=base, backend=backend)

    backend = _check_backend(backend)

    if not isinstance(alpha, (float, int)):
        raise_error(
            TypeError,
            f"``alpha`` must be type float or int, but it is type {type(alpha)}.",
        )

    if alpha < 0.0 or alpha > 2.0:
        raise_error(
            ValueError, f"``alpha`` must be in the interval [0, 2], but it is {alpha}."
        )

    if alpha < 1.0:
        alpha = 2 - alpha

    factor = 1 - alpha

    if len(state.shape) == 1:
        state = backend.outer(state, backend.conj(state.T))

    if len(target.shape) == 1:
        target = backend.outer(target, backend.conj(target.T))

    trace = matrix_power(state, alpha, backend=backend)
    trace = trace @ matrix_power(target, factor, backend=backend)
    trace = backend.trace(trace)

    return (1 - trace) / factor


def entanglement_entropy(
    state: ArrayLike,
    bipartition: list[int] | tuple[int, ...],
    base: float = 2,
    return_spectrum: bool = False,
    backend: Backend = None,
) -> float:
    """Calculates the entanglement entropy :math:`S` of bipartition :math:`A`
    of ``state`` :math:`\\rho`. This is given by

    .. math::
        S(\\rho_{A}) = -\\text{tr}(\\rho_{A} \\, \\log(\\rho_{A})) \\, ,

    where :math:`\\rho_{A} = \\text{tr}_{B}(\\rho)` is the reduced density matrix calculated
    by tracing out the ``bipartition`` :math:`B`.

    Args:
        state (ArrayLike): statevector or density matrix.
        bipartition (list or tuple or ArrayLike): qubits in the subsystem to be traced out.
        base (float, optional): the base of the log. Defaults to :math: `2`.
        return_spectrum: if ``True``, returns ``entropy`` and eigenvalues of ``state``.
            If ``False``, returns only ``entropy``. Default is ``False``.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be used
            in the execution. If ``None``, it uses
            the current backend. Defaults to ``None``.

    Returns:
        float: Entanglement entropy :math:`S` of ``state`` :math:`\\rho`.
    """
    backend = _check_backend(backend)

    if base <= 0.0 or base == 1.0:
        raise_error(ValueError, "log base must be positive and not equal to 1.")

    if (
        (len(state.shape) not in [1, 2])
        or (len(state) == 0)
        or (len(state.shape) == 2 and state.shape[0] != state.shape[1])
    ):
        raise_error(
            TypeError,
            f"state must have dims either (k,) or (k,k), but have dims {state.shape}.",
        )

    reduced_density_matrix = partial_trace(state, bipartition, backend=backend)

    entropy_entanglement = von_neumann_entropy(
        reduced_density_matrix,
        base=base,
        return_spectrum=return_spectrum,
        backend=backend,
    )

    return entropy_entanglement


def conditional_entropy(
    state: ArrayLike,
    partition: list[int] | tuple[int, ...],
    base: float = 2,
    backend: Backend = None,
) -> float:
    """Quantum conditional entropy of a bipartite quantum state.

    Given a qubit ``partition`` :math:`A`, the conditional entropy of state
    :math:`\\rho_{AB}` is given by

    .. math::
        S(A|B) = S(\\rho_{AB}) - S(\\rho_{B}) \\, ,

    where :math:`B` is the remaining qubits that are not in ``partition``,
    :math:`\\rho_{B} = \\text{tr}_{A}(\\rho_{AB})`, and :math:`S(\\cdot)` is the
    :func:`qibo.quantum_info.von_neumann_entropy`. Unlike its classical counterpart,
    it can be negative for entangled states.

    Args:
        state (ArrayLike): statevector or density matrix.
        partition (list or tuple): indices of qubits in partition :math:`A`.
        base (float, optional): the base of the log. Defaults to :math:`2`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be used
            in the execution. If ``None``, it uses the current backend.
            Defaults to ``None``.

    Returns:
        float: Conditional entropy :math:`S(A|B)` of ``state``.

    References:
        1. N. J. Cerf, C. Adami, *Negative entropy and information in quantum mechanics*,
           `Phys. Rev. Lett. 79, 5194 <https://doi.org/10.1103/PhysRevLett.79.5194>`_ (1997).
    """
    backend = _check_backend(backend)

    state_b = partial_trace(state, partition, backend)

    return backend.real(
        von_neumann_entropy(state, base=base, backend=backend)
        - von_neumann_entropy(state_b, base=base, backend=backend)
    )


def linear_entropy(
    state: ArrayLike, normalize: bool = False, backend: Backend = None
) -> float:
    """Linear entropy of a quantum state :math:`\\rho`.

    This is given by

    .. math::
        S_{L}(\\rho) = 1 - \\text{tr}(\\rho^{2}) \\, ,

    which coincides with :func:`qibo.quantum_info.impurity`. If ``normalize=True``,
    it is rescaled by :math:`d / (d - 1)`, with :math:`d = \\text{dim}(\\mathcal{H})`
    the dimension of the Hilbert space, so that the maximally mixed state has
    linear entropy :math:`1`.

    Args:
        state (ArrayLike): statevector or density matrix.
        normalize (bool, optional): if ``True``, normalizes the linear entropy
            to the interval :math:`[0, \\, 1]`. Defaults to ``False``.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be used
            in the execution. If ``None``, it uses the current backend.
            Defaults to ``None``.

    Returns:
        float: Linear entropy :math:`S_{L}` of ``state`` :math:`\\rho`.

    References:
        1. W. H. Zurek, S. Habib, J. P. Paz, *Coherent states via decoherence*,
           `Phys. Rev. Lett. 70, 1187 <https://doi.org/10.1103/PhysRevLett.70.1187>`_ (1993).
    """
    backend = _check_backend(backend)

    if not isinstance(normalize, bool):
        raise_error(
            TypeError,
            f"normalize must be type bool, but it is type {type(normalize)}.",
        )

    entropy = impurity(state, backend=backend)

    if normalize:
        dims = len(state)
        entropy *= dims / (dims - 1)

    return entropy


def relative_entropy_of_coherence(
    state: ArrayLike, base: float = 2, backend: Backend = None
) -> float:
    """Relative entropy of coherence of a quantum state :math:`\\rho`.

    This is given by

    .. math::
        C_{r}(\\rho) = S(\\Delta(\\rho)) - S(\\rho) \\, ,

    where :math:`S(\\cdot)` is the :func:`qibo.quantum_info.von_neumann_entropy`, and
    :math:`\\Delta(\\rho) = \\sum_{k} \\rho_{kk} \\, \\ketbra{k}{k}` is the state
    obtained from :math:`\\rho` by deleting all its off-diagonal elements in
    the computational basis. It is zero if, and only if, :math:`\\rho` is diagonal.

    Args:
        state (ArrayLike): statevector or density matrix.
        base (float, optional): the base of the log. Defaults to :math:`2`.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be used
            in the execution. If ``None``, it uses the current backend.
            Defaults to ``None``.

    Returns:
        float: Relative entropy of coherence :math:`C_{r}` of ``state`` :math:`\\rho`.

    References:
        1. T. Baumgratz, M. Cramer, M. B. Plenio, *Quantifying coherence*,
           `Phys. Rev. Lett. 113, 140401 <https://doi.org/10.1103/PhysRevLett.113.140401>`_
           (2014).
    """
    backend = _check_backend(backend)

    entropy = von_neumann_entropy(state, base=base, backend=backend)

    if len(state.shape) == 1:
        probabilities = backend.abs(state) ** 2
    else:
        probabilities = backend.real(backend.diag(state))

    return backend.real(
        shannon_entropy(probabilities, base=base, backend=backend) - entropy
    )


def stabilizer_renyi_entropy(
    state: ArrayLike,
    alpha: float,
    base: float = 2,
    check_purity: bool = True,
    backend: Backend = None,
) -> float:
    """Stabilizer Rényi entropy of a pure quantum state :math:`\\rho`.

    For a pure :math:`n`-qubit state, the stabilizer Rényi entropy of order
    :math:`\\alpha \\in (0, \\, 1) \\cup (1, \\, \\infty)` is given by

    .. math::
        M_{\\alpha}(\\rho) = \\frac{1}{1 - \\alpha} \\, \\log\\left(
            \\frac{1}{d} \\, \\sum_{P} \\, \\text{tr}^{2 \\alpha}(P \\, \\rho) \\right) \\, ,

    where :math:`d = 2^{n}` and :math:`P` runs over all :math:`4^{n}` Pauli strings.
    In the limit :math:`\\alpha \\to 1`, it reduces to
    :math:`- \\frac{1}{d} \\sum_{P} \\, \\text{tr}^{2}(P \\, \\rho) \\,
    \\log\\left(\\text{tr}^{2}(P \\, \\rho)\\right)`.
    It is zero if, and only if, :math:`\\rho` is a stabilizer state.

    All Pauli expectation values are obtained with a fast Walsh-Hadamard transform,
    which has time complexity :math:`\\mathcal{O}(n \\, 4^{n})`.

    Args:
        state (ArrayLike): normalized statevector or density matrix.
        alpha (float or int): order of the Rényi entropy. It must be positive and finite.
        base (float, optional): the base of the log. Defaults to :math:`2`.
        check_purity (bool, optional): if ``True``, checks if ``state`` is pure. If ``False``,
            it assumes ``state`` is pure. Defaults to ``True``.
        backend (:class:`qibo.backends.abstract.Backend`, optional): backend to be used
            in the execution. If ``None``, it uses the current backend.
            Defaults to ``None``.

    Returns:
        float: Stabilizer Rényi entropy :math:`M_{\\alpha}` of ``state`` :math:`\\rho`.

    References:
        1. L. Leone, S. F. E. Oliviero, A. Hamma, *Stabilizer Rényi entropy*,
           `Phys. Rev. Lett. 128, 050402 <https://doi.org/10.1103/PhysRevLett.128.050402>`_
           (2022).
    """
    backend = _check_backend(backend)

    if (
        (len(state.shape) not in (1, 2))
        or (len(state) == 0)
        or (len(state.shape) == 2 and state.shape[0] != state.shape[1])
    ):
        raise_error(
            TypeError,
            f"state must have dims either (k,) or (k,k), but have dims {state.shape}.",
        )

    nqubits = math.log2(len(state))

    if not nqubits.is_integer():
        raise_error(ValueError, "dimensions of ``state`` must be a power of 2.")

    if not isinstance(alpha, (float, int)):
        raise_error(
            TypeError, f"alpha must be type float, but it is type {type(alpha)}."
        )

    if not 0.0 < alpha < math.inf:
        raise_error(ValueError, "alpha must be positive and finite.")

    if base <= 0.0 or base == 1.0:
        raise_error(ValueError, "log base must be positive and not equal to 1.")

    if not isinstance(check_purity, bool):
        raise_error(
            TypeError,
            f"check_purity must be type bool, but it is type {type(check_purity)}.",
        )

    if check_purity and abs(purity(state, backend=backend) - 1.0) > PRECISION_TOL:
        raise_error(
            NotImplementedError,
            "stabilizer Rényi entropy only implemented for pure quantum states.",
        )

    nqubits = int(nqubits)
    dims = 2**nqubits
    indices = backend.arange(dims)

    # The expectation value of the Pauli string with X-pattern ``shift`` and
    # Z-pattern ``z`` is, up to a phase, the Walsh-Hadamard transform of
    # ``rho[k, k ^ shift]`` over ``k``, evaluated at ``z``.
    total = 0.0
    for shift in range(dims):
        shifted = indices ^ shift

        if len(state.shape) == 1:
            correlations = state * backend.conj(state[shifted])
        else:
            correlations = state[indices, shifted]

        for qubit in range(nqubits):
            correlations = backend.reshape(correlations, (-1, 2, 2**qubit))
            correlations = backend.concatenate(
                (
                    correlations[:, :1] + correlations[:, 1:],
                    correlations[:, :1] - correlations[:, 1:],
                ),
                axis=1,
            )

        probabilities = backend.abs(correlations) ** 2

        if alpha == 1:
            logs = backend.log2(backend.where(probabilities > 0.0, probabilities, 1.0))
            total += backend.sum(probabilities * logs)
        else:
            total += backend.sum(probabilities**alpha)

    if alpha == 1:
        entropy = -total / dims / math.log2(base)
    else:
        entropy = backend.log2(total / dims) / (1 - alpha) / math.log2(base)

    # absolute value if entropy == 0.0 to avoid returning -0.0
    return backend.abs(entropy) if entropy == 0.0 else entropy


def _q_logarithm(x: ArrayLike, q: float) -> ArrayLike:
    """Generalization of logarithm function necessary for classical (relative) Tsallis entropy."""
    factor = 1 - q
    return (x**factor - 1) / factor
