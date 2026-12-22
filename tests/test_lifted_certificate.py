"""Tests for lifted certificates: the exact checker, the numerical search and the solver behind it."""
from __future__ import annotations

import random
import unittest
from dataclasses import replace
from fractions import Fraction as F

from control.lifted_certificate import (
    Certificate, Circuit, LiftedSystem, Lin, Proof, apply_step, check, check_proof, circuit_facts, explain_check,
    lyapunov, next_state, row_value, run_circuit,
)
from control.lifted_sdp import MatrixProgram, solve
from control.lifted_search import SearchFailure, find_certificate


def toy(*, growth=F(1, 2), rate=(1, 1), eps=0, error=F(0), idle=False) -> LiftedSystem:
    """x+ = x + (growth x + u)/4 - x^3/16, with u = -2x for x > 0 and u = -3x for x < 0.

    V = x^2 on |x| <= 1. For growth 1/2 the worst ratio V(x+)/V(x) is 0.39.
    ``idle`` adds a neuron that never switches there, and takes its value away again.
    """
    c = Circuit(("x",))
    (x,) = c.state
    u = c.relu(-x, "down") * 3 - c.relu(x, "up") * 2
    if idle:
        u = u + c.relu(x + 3, "idle") - (x + 3)
    if error:
        u = u + c.disturbance(-error, error, "d")
    cube = c.mul(c.mul(x, x, "xx"), x, "xxx")
    return c.finish(
        name="toy", out=[x + (x * growth + u) * F(1, 4) - cube * F(1, 16)], p=[[1024]], c=1024, eps=eps,
        rn=rate[0], m=rate[1], safe=[("u <= 4", 4 - u), ("-4 <= u", u + 4)],
    )


def altered(cert: Certificate, change) -> list[Certificate]:
    """``cert`` with one proof replaced by ``change(proof)``, for every proof in it."""
    out = [replace(cert, main=change(cert.main))]
    for k, p in enumerate(cert.safe):
        out.append(replace(cert, safe=cert.safe[:k] + (change(p),) + cert.safe[k + 1 :]))
    for k, step in enumerate(cert.steps):
        for j, p in enumerate(step.proofs):
            new = replace(step, proofs=step.proofs[:j] + (change(p),) + step.proofs[j + 1 :])
            out.append(replace(cert, steps=cert.steps[:k] + (new,) + cert.steps[k + 1 :]))
    return out


class TestExactChecker(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.system = toy()
        cls.cert = find_certificate(cls.system)

    def test_accepts_the_searched_certificate(self) -> None:
        self.assertEqual(explain_check(self.system, self.cert), [])
        self.assertEqual(len(self.cert.safe), 2)

    def test_every_single_changed_multiplier_is_rejected(self) -> None:
        proofs = [self.cert.main, *self.cert.safe, *(p for s in self.cert.steps for p in s.proofs)]
        for i in range(max(len(p.terms) for p in proofs)):
            def bump(p: Proof) -> Proof:
                if i >= len(p.terms):
                    return replace(p, terms=p.terms[:-1])
                t = p.terms[i]
                return replace(p, terms=p.terms[:i] + ((t[0], t[1] + 1) + t[2:],) + p.terms[i + 1 :])

            for bad in altered(self.cert, bump):
                self.assertFalse(check(self.system, bad))

    def test_too_few_digits_are_rejected(self) -> None:
        """The identity is right, but packed numbers could overlap: the checker must not trust it."""
        for change in (lambda p: replace(p, b=p.b - 1), lambda p: replace(p, w=p.w - 1), lambda p: replace(p, b=0, w=0)):
            for bad in altered(self.cert, change):
                self.assertFalse(check(self.system, bad))

    def test_negative_multipliers_are_rejected(self) -> None:
        """2^k T = T' - (T' - 2^k T) would prove anything if squares could be subtracted."""
        x, one = ((0, 1),), ((1, 1),)
        minus_x2 = ("smul", -1, ("out", x, x))
        facts = circuit_facts(self.system)
        self.assertFalse(check_proof(self.system, facts, minus_x2, Proof(0, 8, 8, (("sq", -1, x),))))
        plus_x2 = ("smul", 1, ("out", x, x))
        self.assertTrue(check_proof(self.system, facts, plus_x2, Proof(0, 8, 8, (("sq", 1, x),))))
        self.assertFalse(check_proof(self.system, facts, plus_x2, Proof(0, 8, 8, (("sq", 1, one),))))

    def test_the_certificate_fits_only_this_loop(self) -> None:
        s = self.system
        others = {
            "level": replace(s, c=s.c + 1),
            "rate": replace(s, rn=0),
            "energy": replace(s, p=(((0, s.p[0][0][1] + 1),),)),
            "neuron": replace(s, ops=(replace(s.ops[0], a=((0, s.ops[0].a[0][1] - 1),)),) + s.ops[1:]),
            "dynamics": replace(s, out=(((s.out[0][0][0], s.out[0][0][1] + 1),) + s.out[0][1:],)),
            "clamp": replace(s, safe=(tuple((i, v - (i == s.one)) for i, v in s.safe[0]),) + s.safe[1:]),
            "extra safety row": replace(s, safe=s.safe + (s.safe[0],)),
            "register read too early": replace(s, ops=(replace(s.ops[0], a=((s.register(1), 1),)),) + s.ops[1:]),
            "eps above c": replace(s, eps=s.c + 1),
            "rate above 1": replace(s, rn=3),
        }
        for what, other in others.items():
            self.assertTrue(explain_check(other, self.cert), what)

    def test_facts_hold_on_real_trajectories(self) -> None:
        """The facts a proof may use are true of the circuit itself."""
        system = toy(eps=64, error=F(1, 32))
        cert = find_certificate(system)
        facts = circuit_facts(system)
        for step in cert.steps:
            facts = apply_step(system, facts, step)
        noise = next(k for k, op in enumerate(system.ops) if op.kind == "inp")
        rng = random.Random(0)
        for _ in range(200):
            z = run_circuit(system, [F(rng.randrange(-512, 513), 512)], {noise: F(rng.randrange(-32, 33), 1024)})
            for f in facts:
                if f.kind == "ge":
                    self.assertGreaterEqual(row_value(f.a, z), 0, f.label)
                elif f.kind == "prod":
                    self.assertEqual(row_value(f.a, z) * row_value(f.b, z), row_value(f.w, z), f.label)
                else:
                    value = lambda q: {
                        "zero": lambda: 0,
                        "out": lambda: row_value(q[1], z) * row_value(q[2], z),
                        "smul": lambda: q[1] * value(q[2]),
                        "add": lambda: value(q[1]) + value(q[2]),
                    }[q[0]]()
                    self.assertGreaterEqual(value(f.q), 0, f.label)
            v, after = lyapunov(system, z[:1]), lyapunov(system, next_state(system, z))
            self.assertLessEqual(after - system.eps, F(system.rn, 2**system.m) * (v - system.eps))


class TestSearch(unittest.TestCase):
    def test_no_certificate_for_false_claims(self) -> None:
        for what, system in {
            "unstable loop": toy(growth=F(9)),
            "decay faster than the loop": toy(rate=(3, 3)),  # 0.375 < 0.39
            "decay to the origin in spite of a disturbance": toy(error=F(1, 8)),
        }.items():
            with self.assertRaises(SearchFailure, msg=what):
                find_certificate(system)

    def test_claims_on_the_edge(self) -> None:
        def loop(step, *, safe=(), **claim) -> LiftedSystem:
            c = Circuit(("x",))
            claim = {"c": 1024, "eps": 0, "rn": 1, "m": 1, **claim}
            return c.finish(name="edge", out=[step(c, c.state[0])], p=[[1024]], safe=list(safe), **claim)

        half = lambda c, x: x * F(1, 2)
        for what, system in {
            "nothing moves": loop(lambda c, x: x, rn=2),
            "everything stops at once": loop(lambda c, x: x * 0, rn=0, m=0),
            "product with zero": loop(lambda c, x: half(c, x) + c.mul(x * 0, x, "w")),
            "neuron without input": loop(lambda c, x: half(c, x) + c.relu(x * 0, "r")),
            "safety row 0 >= 0": loop(half, safe=[("0 >= 0", Lin({}))]),
        }.items():
            with self.subTest(what):
                self.assertEqual(explain_check(system, find_certificate(system)), [])
        for what, system in {
            "grows": loop(lambda c, x: x * 2),
            "region without interior": loop(half, c=0),
            "final level above the region": loop(half, eps=2048),
            "rate above 1": loop(half, rn=3),
            "safety row that fails": loop(half, safe=[("0 >= 1", Lin.const(-1))]),
        }.items():
            with self.subTest(what), self.assertRaises(SearchFailure):
                find_certificate(system)

    def test_disturbed_loop_reaches_a_small_ball(self) -> None:
        system = toy(eps=64, error=F(1, 8))
        self.assertTrue(check(system, find_certificate(system)))


class TestSolver(unittest.TestCase):
    def test_known_optimum(self) -> None:
        # max t with diag(1, 3) - x diag(-1, 1) - t I >= 0 and x >= 0 is t = 2 at x = 1
        prog = MatrixProgram(2)
        e, f = prog.vector([1.0, 0.0]), prog.vector([0.0, 1.0])
        prog.target = [(1.0, e, e), (3.0, f, f)]
        prog.add_fact([(-1.0, e, e), (1.0, f, f)], inequality=True)
        sol = solve(prog)
        self.assertAlmostEqual(sol.t, 2.0, places=5)
        self.assertAlmostEqual(sol.x[0] / prog.norms[0], 1.0, places=4)

    def test_sign_of_inequality_multipliers(self) -> None:
        # The same fact with the opposite sign cannot help: t = 1 at x = 0
        prog = MatrixProgram(2)
        e, f = prog.vector([1.0, 0.0]), prog.vector([0.0, 1.0])
        prog.target = [(1.0, e, e), (3.0, f, f)]
        prog.add_fact([(1.0, e, e), (-1.0, f, f)], inequality=True)
        self.assertAlmostEqual(solve(prog).t, 1.0, places=4)
        # ... unless the fact is an equation, whose multiplier may be negative
        prog.facts.clear(), prog.inequality.clear(), prog.norms.clear()
        prog.add_fact([(1.0, e, e), (-1.0, f, f)], inequality=False)
        self.assertAlmostEqual(solve(prog).t, 2.0, places=4)


if __name__ == "__main__":
    unittest.main()
