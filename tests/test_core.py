import math
import unittest

from chebyshev_polynomial_py import (
    chebyshev_t,
    chebyshev_u,
    chebyshev_t_array,
    chebyshev_u_array,
    chebyshev_nodes,
)


EPS = 1e-12


class TestChebyshevT(unittest.TestCase):
    def test_degree_zero_is_one(self):
        for x in (-1.0, -0.5, 0.0, 0.5, 1.0, 2.0):
            self.assertAlmostEqual(chebyshev_t(0, x), 1.0, places=12)

    def test_degree_one_is_x(self):
        for x in (-1.0, -0.25, 0.0, 0.25, 1.0):
            self.assertAlmostEqual(chebyshev_t(1, x), x, places=12)

    def test_low_degrees_match_closed_form(self):
        # T_2 = 2x^2 - 1, T_3 = 4x^3 - 3x, T_4 = 8x^4 - 8x^2 + 1
        for x in (-0.9, -0.3, 0.0, 0.3, 0.9):
            self.assertAlmostEqual(chebyshev_t(2, x), 2 * x * x - 1, places=12)
            self.assertAlmostEqual(chebyshev_t(3, x), 4 * x ** 3 - 3 * x, places=12)
            self.assertAlmostEqual(
                chebyshev_t(4, x), 8 * x ** 4 - 8 * x * x + 1, places=12
            )

    def test_at_one_is_always_one(self):
        for n in range(0, 30):
            self.assertAlmostEqual(chebyshev_t(n, 1.0), 1.0, places=10)

    def test_at_minus_one_alternates(self):
        for n in range(0, 30):
            want = 1.0 if n % 2 == 0 else -1.0
            self.assertAlmostEqual(chebyshev_t(n, -1.0), want, places=10)

    def test_negative_degree_raises(self):
        with self.assertRaises(ValueError):
            chebyshev_t(-1, 0.0)

    def test_non_integer_degree_raises(self):
        with self.assertRaises(TypeError):
            chebyshev_t(2.0, 0.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            chebyshev_t("2", 0.0)  # type: ignore[arg-type]


class TestChebyshevU(unittest.TestCase):
    def test_degree_zero_is_one(self):
        for x in (-1.0, 0.0, 1.0):
            self.assertAlmostEqual(chebyshev_u(0, x), 1.0, places=12)

    def test_degree_one_is_two_x(self):
        for x in (-1.0, -0.4, 0.0, 0.4, 1.0):
            self.assertAlmostEqual(chebyshev_u(1, x), 2.0 * x, places=12)

    def test_low_degrees_match_closed_form(self):
        # U_2 = 4x^2 - 1, U_3 = 8x^3 - 4x
        for x in (-0.7, -0.2, 0.0, 0.2, 0.7):
            self.assertAlmostEqual(chebyshev_u(2, x), 4 * x * x - 1, places=12)
            self.assertAlmostEqual(chebyshev_u(3, x), 8 * x ** 3 - 4 * x, places=12)

    def test_at_one_is_n_plus_one(self):
        for n in range(0, 20):
            self.assertAlmostEqual(chebyshev_u(n, 1.0), float(n + 1), places=10)

    def test_at_minus_one_alternates_with_sign(self):
        for n in range(0, 20):
            want = float(n + 1) if n % 2 == 0 else -float(n + 1)
            self.assertAlmostEqual(chebyshev_u(n, -1.0), want, places=10)

    def test_negative_degree_raises(self):
        with self.assertRaises(ValueError):
            chebyshev_u(-3, 0.0)


class TestArrays(unittest.TestCase):
    def test_t_array_length_and_values(self):
        got = chebyshev_t_array(4, 0.5)
        self.assertEqual(len(got), 5)
        for k, value in enumerate(got):
            self.assertAlmostEqual(value, chebyshev_t(k, 0.5), places=12)

    def test_u_array_length_and_values(self):
        got = chebyshev_u_array(4, 0.5)
        self.assertEqual(len(got), 5)
        for k, value in enumerate(got):
            self.assertAlmostEqual(value, chebyshev_u(k, 0.5), places=12)

    def test_zero_degree_array_is_single_element(self):
        self.assertEqual(chebyshev_t_array(0, 2.0), [1.0])
        self.assertEqual(chebyshev_u_array(0, 2.0), [1.0])

    def test_arrays_reject_negative_degree(self):
        with self.assertRaises(ValueError):
            chebyshev_t_array(-1, 0.0)
        with self.assertRaises(ValueError):
            chebyshev_u_array(-1, 0.0)


class TestNodes(unittest.TestCase):
    def test_count_and_range(self):
        nodes = chebyshev_nodes(8)
        self.assertEqual(len(nodes), 8)
        for x in nodes:
            self.assertGreaterEqual(x, -1.0 - EPS)
            self.assertLessEqual(x, 1.0 + EPS)

    def test_ascending_order(self):
        nodes = chebyshev_nodes(10)
        for a, b in zip(nodes, nodes[1:]):
            self.assertLess(a, b)

    def test_are_roots_of_t_n(self):
        for n in (1, 2, 3, 5, 9):
            for x in chebyshev_nodes(n):
                self.assertAlmostEqual(chebyshev_t(n, x), 0.0, places=10)

    def test_single_node_is_zero(self):
        nodes = chebyshev_nodes(1)
        self.assertEqual(len(nodes), 1)
        self.assertAlmostEqual(nodes[0], 0.0, places=12)

    def test_zero_nodes_raises(self):
        with self.assertRaises(ValueError):
            chebyshev_nodes(0)

    def test_negative_nodes_raises(self):
        with self.assertRaises(ValueError):
            chebyshev_nodes(-2)


if __name__ == "__main__":
    unittest.main()
