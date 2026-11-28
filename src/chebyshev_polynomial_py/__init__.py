"""Chebyshev polynomials of the first and second kind.

Public surface:

* :func:`chebyshev_t` -- T_n(x), first kind
* :func:`chebyshev_u` -- U_n(x), second kind
* :func:`chebyshev_t_array` -- all T_0..T_n at a point
* :func:`chebyshev_u_array` -- all U_0..U_n at a point
* :func:`chebyshev_nodes` -- Chebyshev-Gauss nodes on [-1, 1]
"""

from .core import (
    chebyshev_t,
    chebyshev_u,
    chebyshev_t_array,
    chebyshev_u_array,
    chebyshev_nodes,
)

__all__ = [
    "chebyshev_t",
    "chebyshev_u",
    "chebyshev_t_array",
    "chebyshev_u_array",
    "chebyshev_nodes",
]

__version__ = "0.1.0"
