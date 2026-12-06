# chebyshev_polynomial_py

Evaluates Chebyshev polynomials of the first and second kind via the
three-term recurrence, for approximation and interpolation on [-1, 1].

```python
from chebyshev_polynomial_py import (
    chebyshev_t,
    chebyshev_u,
    chebyshev_t_array,
    chebyshev_u_array,
    chebyshev_nodes,
)

chebyshev_t(3, 0.5)          # 4*0.5**3 - 3*0.5 = -1.0
chebyshev_u(2, 0.5)          # 4*0.5**2 - 1 = 0.0
chebyshev_t_array(4, 0.5)    # [T_0(0.5), ..., T_4(0.5)]
chebyshev_u_array(4, 0.5)    # [U_0(0.5), ..., U_4(0.5)]
chebyshev_nodes(5)           # 5 Chebyshev-Gauss nodes, ascending
```

## Why this exists

The closed forms ``T_n(x) = cos(n * acos(x))`` and
``U_n(x) = sin((n+1) * acos(x)) / sin(acos(x))`` are short but numerically
poor near the endpoints: ``acos`` loses precision as x approaches +/-1, and
the ``sin`` in the denominator of U_n underflows. Evaluating the three-term
recurrence instead costs O(n) per call but stays accurate right up to the
endpoints, which is exactly where Chebyshev interpolation spends its nodes.

The trade-off is that this library evaluates one polynomial at a time rather
than summing a coefficient vector with Clenshaw's algorithm. If you have a
fixed list of coefficients and need many evaluations, a Clenshaw sum is the
better tool; if you need T_n or U_n at a point, this is the right one.

## API

* ``chebyshev_t(n, x)`` -- ``T_n(x)``, first kind. ``n`` must be a
  non-negative ``int``; ``x`` is coerced to ``float``.
* ``chebyshev_u(n, x)`` -- ``U_n(x)``, second kind. Same contract.
* ``chebyshev_t_array(n, x)`` -- ``[T_0(x), ..., T_n(x)]``, length ``n+1``.
* ``chebyshev_u_array(n, x)`` -- ``[U_0(x), ..., U_n(x)]``, length ``n+1``.
* ``chebyshev_nodes(n)`` -- the ``n`` Chebyshev-Gauss nodes on [-1, 1],
  ascending. These are the roots of ``T_n``.

A negative degree raises ``ValueError``; a non-integer degree raises
``TypeError``. ``chebyshev_nodes(0)`` raises ``ValueError`` because an empty
node set is not a usable interpolation basis.

## The awkward edge

``chebyshev_nodes`` returns the roots of ``T_n``, which are interior to
[-1, 1]. They are not the extrema of ``T_n`` (those include the endpoints
+/-1). If you want the Chebyshev-Lobatto nodes, you have to build them
yourself; this library deliberately ships only the Gauss nodes.

## Performance

The window keeps a bounded buffer, so `push` is constant time and memory does not
grow with the length of the stream. `peak` and `trough` are linear in the window
size, which is the trade that keeps `push` cheap.

