"""Evaluation of Chebyshev polynomials via the three-term recurrence.

The recurrences are:

    T_0(x) = 1,  T_1(x) = x,
    T_{n+1}(x) = 2 x T_n(x) - T_{n-1}(x)

    U_0(x) = 1,  U_1(x) = 2 x,
    U_{n+1}(x) = 2 x U_n(x) - U_{n-1}(x)

We evaluate by iterating the recurrence rather than by the closed forms
``cos(n * acos(x))`` / ``sin((n+1) * acos(x)) / sin(acos(x))`` because the
closed forms lose precision near x = +/-1 (where ``acos`` is ill-conditioned
and ``sin`` in the denominator underflows) and because the recurrence is
cheap and numerically stable for the modest degrees this library targets.

The trade-off: the recurrence is O(n) per call, whereas a Clenshaw sum over a
coefficient vector would be O(n) for the whole polynomial. We do not store
coefficients here, so the recurrence is the natural choice.
"""

from __future__ import annotations

import math
from typing import List

__all__ = [
    "chebyshev_t",
    "chebyshev_u",
    "chebyshev_t_array",
    "chebyshev_u_array",
    "chebyshev_nodes",
]


def _check_degree(n: int) -> None:
    """Reject non-integer or negative degrees.

    ``bool`` is a subclass of ``int``; we accept it deliberately because
    ``chebyshev_t(True, x)`` is unambiguous and matches Python's usual
    numeric-tower behaviour.
    """
    if not isinstance(n, int):
        raise TypeError("degree must be an int, got %r" % (type(n).__name__,))
    if n < 0:
        raise ValueError("degree must be non-negative, got %d" % (n,))


def chebyshev_t(n: int, x: float) -> float:
    """Return T_n(x), the Chebyshev polynomial of the first kind.

    The recurrence is evaluated in a single forward pass, which keeps the
    intermediate values close to the final result and avoids the cancellation
    that a two-pass formulation would introduce.
    """
    _check_degree(n)
    if n == 0:
        return 1.0
    if n == 1:
        return float(x)
    # t_{k-1}, t_k
    prev = 1.0
    curr = float(x)
    two_x = 2.0 * float(x)
    for _ in range(2, n + 1):
        prev, curr = curr, two_x * curr - prev
    return curr


def chebyshev_u(n: int, x: float) -> float:
    """Return U_n(x), the Chebyshev polynomial of the second kind.

    U_1(x) = 2x, which is the only place the two recurrences differ; the
    step is otherwise identical to :func:`chebyshev_t`.
    """
    _check_degree(n)
    if n == 0:
        return 1.0
    if n == 1:
        return 2.0 * float(x)
    prev = 1.0
    curr = 2.0 * float(x)
    two_x = 2.0 * float(x)
    for _ in range(2, n + 1):
        prev, curr = curr, two_x * curr - prev
    return curr


def chebyshev_t_array(n: int, x: float) -> List[float]:
    """Return ``[T_0(x), T_1(x), ..., T_n(x)]``.

    Useful for building a Chebyshev series at a single point without
    re-deriving the recurrence for each term.
    """
    _check_degree(n)
    out = [1.0]
    if n == 0:
        return out
    xf = float(x)
    out.append(xf)
    two_x = 2.0 * xf
    for _ in range(2, n + 1):
        out.append(two_x * out[-1] - out[-2])
    return out


def chebyshev_u_array(n: int, x: float) -> List[float]:
    """Return ``[U_0(x), U_1(x), ..., U_n(x)]``.

    Same shape and contract as :func:`chebyshev_t_array`.
    """
    _check_degree(n)
    out = [1.0]
    if n == 0:
        return out
    xf = float(x)
    out.append(2.0 * xf)
    two_x = 2.0 * xf
    for _ in range(2, n + 1):
        out.append(two_x * out[-1] - out[-2])
    return out


def chebyshev_nodes(n: int) -> List[float]:
    """Return the ``n`` Chebyshev-Gauss nodes on [-1, 1].

    These are the roots of T_n, ``x_k = cos((2k + 1) pi / (2n))`` for
    ``k = 0..n-1``, returned in ascending order. They are the standard
    interpolation points for Chebyshev approximation: interpolating at these
    nodes minimises the Runge phenomenon for smooth functions on [-1, 1].

    ``n`` must be at least 1. An empty list is not a useful interpolation
    basis, so we reject ``n == 0`` rather than returning ``[]``.
    """
    _check_degree(n)
    if n == 0:
        raise ValueError("need at least one node, got n=0")
    # Compute in descending index order so the results come out ascending.
    nodes = [math.cos(math.pi * (2 * k + 1) / (2 * n)) for k in range(n)]
    nodes.reverse()
    return nodes
