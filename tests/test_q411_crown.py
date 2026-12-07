"""Unit tests for Q4.11 CROWN Aff2 parity with Lean 4 and BSP sharding soundness."""
import unittest

from control.q411_crown import (
    Q_SCALE,
    Q_WEIGHT_STEP,
    QBox1,
    QBox2,
    aff_add,
    aff_lower,
    aff_mul,
    aff_relu,
    aff_scale,
    aff_upper,
    aff_v,
    aff_x,
    ediv_ceil,
    ediv_floor,
    is_q4_11_int,
    quantize_q4_11,
    to_real,
)


class TestQ411Crown(unittest.TestCase):
    def test_ediv_matches_lean_int_ediv(self):
        for a in (-5000, -2049, -2048, -1, 0, 1, 2048, 5000):
            for s in (2, 512, 2048, Q_SCALE):
                q = ediv_floor(a, s)
                self.assertLessEqual(s * q, a)
                self.assertLess(a, s * (q + 1))
                c = ediv_ceil(a, s)
                self.assertLessEqual(a, s * c)
                self.assertLess(s * (c - 1), a)

    def test_q411_quantization_divisible_by_step(self):
        for val in (-3.5, -0.1234, 0.0, 0.0005, 1.75, 4.0):
            q = quantize_q4_11(val)
            self.assertTrue(is_q4_11_int(q))
            self.assertEqual(q % Q_WEIGHT_STEP, 0)
            self.assertFalse(is_q4_11_int(q + 1))

    def test_aff_mul_and_relu_enclosure(self):
        box = QBox2(QBox1(-262144, 524288), QBox1(-524288, 262144))
        rx, rv = box.x.radius(), box.v.radius()
        ax, av = aff_x(box), aff_v(box)
        prod = aff_mul(rx, rv, ax, av)
        relu = aff_relu(rx, rv, aff_add(ax, aff_scale(rx, rv, Q_SCALE // 2, av)))
        p_lo, p_hi = to_real(aff_lower(rx, rv, prod)), to_real(aff_upper(rx, rv, prod))
        r_lo, r_hi = to_real(aff_lower(rx, rv, relu)), to_real(aff_upper(rx, rv, relu))
        for ix in range(11):
            x = to_real(box.x.lo + (box.x.hi - box.x.lo) * ix // 10)
            for iv in range(11):
                v = to_real(box.v.lo + (box.v.hi - box.v.lo) * iv // 10)
                self.assertLessEqual(p_lo - 1e-12, x * v)
                self.assertLessEqual(x * v, p_hi + 1e-12)
                rv_exact = max(0.0, x + 0.5 * v)
                self.assertLessEqual(r_lo - 1e-12, rv_exact)
                self.assertLessEqual(rv_exact, r_hi + 1e-12)


if __name__ == "__main__":
    unittest.main()
