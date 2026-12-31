"""The certified circuits describe the Forge's own plants and controllers, and nothing else."""
from __future__ import annotations

import itertools
import json
import random
import unittest
from dataclasses import asdict
from fractions import Fraction as F

from control.clf_cbf_crown_nd import (
    CLFCBF_STEP_AFF_REGISTRY, Q411Mlp, build_smoke_clfcbf_system, dual_isa_parity, lower_networks_to_dual_isa_pcbm,
)
from control.lifted_certificate import lyapunov, next_state, row_value, run_circuit
from control.lifted_systems import (
    CERTIFIED_LOOPS, PLANTS, STATES, TRAINED_LOOPS, Floats, integer_runtime_error, load_networks, network_loop,
    squared_reach, trained_loop,
)
from control.lifted_train import RECIPES, Policy, Sampler, decrease_matrix, linearise, plant_step, train, worst_ratio
from control.polytope_crown_6d import (
    STEP_AFF_REGISTRY, affn_const, affn_lower, affn_upper, eval_mlpn_exact_q20, load_certified_system,
)

Q = 1 << 20
NETWORK_LOOPS = tuple(RECIPES)


def controller(name: str) -> Q411Mlp:
    net = load_networks()[name]
    rows = lambda m: tuple(map(tuple, m))
    n, h, m = len(net["w1_q20"][0]), len(net["w1_q20"]), len(net["w2_q20"])
    return Q411Mlp(n, h, m, rows(net["w1_q20"]), (0,) * h, rows(net["w2_q20"]), (0,) * m)


def region(system, rng: random.Random) -> Sampler:
    """Random states with V <= c. The clamp is only absent from the circuit because it never acts there."""
    p = [[float(dict(r).get(j, 0)) for j in range(system.n)] for r in system.p]
    return Sampler(p, float(system.c), rng)


def state_limits(system) -> dict[str, F]:
    """The limit of every coordinate, read off the safety rows ``limit - x >= 0`` and ``limit + x >= 0``."""
    limits = {}
    for i, name in enumerate(system.state_names):
        upper, lower = ({j: F(v, 2**system.e) for j, v in r} for r in system.safe[2 * i : 2 * i + 2])
        limits[name] = upper[system.one]
        if (upper, lower) != ({i: -1, system.one: limits[name]}, {i: 1, system.one: limits[name]}):
            raise AssertionError(f"{system.name} does not bound {name}")
    return limits


def forge_step(registry, name: str, params, state, command) -> list[F]:
    """One step of the Forge's own integer plant model at a single point, in real units."""
    radii = (0,) * len(state)
    points = lambda vs: [affn_const(len(state), v) for v in vs]
    after = registry[name](radii, params, points(state), points(command))
    return [F(affn_lower(radii, v) + affn_upper(radii, v), 2 * Q) for v in after]


class TestCircuitsMatchTheForge(unittest.TestCase):
    def test_new_plants(self) -> None:
        rng = random.Random(1)
        for name in NETWORK_LOOPS:
            spec = build_smoke_clfcbf_system(name)[0]
            params = load_networks()[name]["recipe"]["params_q20"]
            self.assertEqual(params, spec.params)  # the constants are the repository's, not new ones
            system, net = network_loop(name, rho=(1, 0)), controller(name)
            draw = region(system, rng)
            for _ in range(40):
                s = [int(v * Q) for v in draw(1.0)]
                z = run_circuit(system, [F(v, Q) for v in s])
                expected = forge_step(CLFCBF_STEP_AFF_REGISTRY, name, params, s, net.eval_q20(s))
                for a, b in zip(next_state(system, z), expected):
                    self.assertLess(abs(a - b), F(16, Q))  # rounding of the integer model

    def test_phase2_plants(self) -> None:
        rng = random.Random(2)
        for name in TRAINED_LOOPS:
            spec, system = load_certified_system(name)[0], trained_loop(name)
            draw = region(system, rng)
            for _ in range(40):
                s = [int(v * Q) for v in draw(1.0)]
                z = run_circuit(system, [F(v, Q) for v in s])
                command = eval_mlpn_exact_q20(spec.controller, s, spec.u_clamps_q20)
                expected = forge_step(STEP_AFF_REGISTRY, name, spec.params, s, command)
                for a, b in zip(next_state(system, z), expected):
                    self.assertLess(abs(a - b), F(16, Q))

    def test_registered_claims(self) -> None:
        """What is claimed, spelled out: a change here is a change of the theorem."""
        claims = {n: (s.n, F(s.rn, 2**s.m), F(s.eps, s.c), len(s.safe)) for n, s in ((n, f()) for n, f in CERTIFIED_LOOPS.items())}
        self.assertEqual({n: c for n, c in claims.items() if n not in TRAINED_LOOPS}, {
            "cartpole4d": (4, F(31, 32), F(1073, 107374), 12),
            "plaquette4q8d": (8, F(13, 16), 0, 24),
            "plaquette4q8d_robust": (8, F(7, 8), F(1, 1024), 24),
            "plaquette4q8d_strict": (8, F(7, 8), F(4, 123), 24),
            "quadrotor3d12d": (12, F(61, 64), 0, 32),
            "quadrotor3d12d_robust": (12, F(61, 64), F(1, 1024), 32),
            "quadrotor3d12d_strict": (12, F(61, 64), F(4, 149), 32),
        })
        for name in TRAINED_LOOPS:
            n, rate, eps, _ = claims[name]
            self.assertEqual((n, rate), (load_certified_system(name)[0].dim, F(31, 32)))
            self.assertLess(abs(eps - F(1, 100)), F(1, 10**6))

    def test_every_coordinate_is_bounded(self) -> None:
        """So the region is bounded, and the limits say how large it is: none exceeds the reach by over 2.5%."""
        for name, loop in CERTIFIED_LOOPS.items():
            system = loop()
            p = [[dict(r).get(j, 0) for j in range(system.n)] for r in system.p]
            for (x, limit), square in zip(state_limits(system).items(), squared_reach(p, system.c)):
                self.assertTrue(square < limit**2 < square * F(205, 200) ** 2, (name, x))

    def test_reach_of_a_region(self) -> None:
        self.assertEqual(squared_reach([[2, 1], [1, 2]], 3), [2, 2])
        self.assertEqual(squared_reach([[1, 0], [0, 4]], 1), [1, F(1, 4)])
        for unbounded in ([[1, 0], [0, -1]], [[1, 1], [1, 1]], [[-1, 0], [0, -1]]):
            with self.assertRaisesRegex(ValueError, "not positive definite"):
                squared_reach(unbounded, 1)
        with self.assertRaisesRegex(ValueError, "not symmetric"):
            squared_reach([[1, 1], [0, 1]], 1)

    def test_only_the_strict_loops_keep_to_the_unsafe_set_of_the_old_certificates(self) -> None:
        for name in NETWORK_LOOPS:
            spec = build_smoke_clfcbf_system(name)[0]
            recipe = {x: F(v, Q) for x, v in load_networks()[name]["recipe"]["limits_q20"].items()}
            limits = {n: state_limits(CERTIFIED_LOOPS[n]()) for n in (name, name + "_robust", name + "_strict")}
            for axis in spec.unsafe_axes:
                x = STATES[name][axis]
                self.assertLess(limits[name + "_strict"][x] * Q, spec.unsafe_coord_limit_q20)
                self.assertGreater(limits[name][x] * Q, 5 * spec.unsafe_coord_limit_q20)
            for loop in (name, name + "_robust"):
                self.assertEqual({x: limits[loop][x] for x in recipe}, recipe)

    def test_commands_stay_below_the_clamp(self) -> None:
        for name in NETWORK_LOOPS:
            system = CERTIFIED_LOOPS[name]()
            z = run_circuit(system, [F(v, Q) for v in range(100, 100 + system.n)])
            u = [sum((F(w, Q) * z[system.register(j)] for j, w in enumerate(row)), F(0)) for row in load_networks()[name]["w2_q20"]]
            values = [F(row_value(r, z), 2**system.e) for r in system.safe[2 * system.n :]]
            self.assertEqual(values, [v for ui in u for v in (4 - ui, 4 + ui)])


class TestNetworks(unittest.TestCase):
    def test_file_belongs_to_the_recipes(self) -> None:
        for name, recipe in RECIPES.items():
            self.assertEqual(load_networks()[name]["recipe"], json.loads(json.dumps(asdict(recipe))))

    def test_networks_are_q411_and_no_linear_laws(self) -> None:
        for name in NETWORK_LOOPS:
            net = controller(name)
            self.assertTrue(net.is_valid_q411(require_zero_bias=True))
            self.assertLess(net.hidden_dim, 2 * net.out_dim)  # without biases a linear law needs a pair of neurons per output
            s = [Q // 16 * (-1) ** (i // 2) for i in range(net.in_dim)]
            forward, backward = net.eval_q20(s), net.eval_q20([-v for v in s])
            self.assertGreater(max(abs(a + b) for a, b in zip(forward, backward)), max(map(abs, forward)) // 10)

    def test_no_smaller_network_without_biases_could_work(self) -> None:
        """Without control V grows by over 1% per step in a 4D space of directions, and four neurons
        without biases are all silent in at least one of those."""
        for name in NETWORK_LOOPS:
            net = load_networks()[name]
            step = plant_step(name, {k.removesuffix("_q20"): v / Q for k, v in net["recipe"]["params_q20"].items()})
            n, p = len(net["p"]), net["p"]
            a, _ = linearise(step, n, 4)
            growth = [[sum(a[k][i] * p[k][l] * a[l][j] for k in range(n) for l in range(n)) - 1.01 * p[i][j] for j in range(n)] for i in range(n)]
            growing = 0
            for i in range(n):  # elimination keeps the number of positive eigenvalues (Sylvester)
                growing += growth[i][i] > 0
                for r in range(i + 1, n):
                    k = growth[r][i] / growth[i][i]
                    growth[r] = [x - k * y for x, y in zip(growth[r], growth[i])]
            self.assertEqual((growing, len(net["w1_q20"])), (4, 5))

    def test_integer_controller_is_covered_by_the_robust_claim(self) -> None:
        rng = random.Random(3)
        for name in NETWORK_LOOPS:
            data, net = load_networks()[name], controller(name)
            bound = integer_runtime_error(data)
            self.assertLess(7 * bound, F(1, 1024))  # the certified actuator error
            system = network_loop(name, rho=(1, 0))
            for _ in range(200):
                exact = [F(rng.randrange(-(2**30), 2**30), 2**32) for _ in range(net.in_dim)]
                z = run_circuit(system, exact)
                ideal = [sum(F(w, Q) * z[system.register(j)] for j, w in enumerate(row)) for row in data["w2_q20"]]
                rounded = net.eval_q20([int(v * Q // 1) for v in exact])
                self.assertLessEqual(max(abs(F(a, Q) - b) for a, b in zip(rounded, ideal)), bound)

    def test_integer_runtime_keeps_the_claims(self) -> None:
        """Try to refute the theorems that allow for errors with the Forge's own integer controller and plant."""
        rng = random.Random(4)
        for name, kind in itertools.product(NETWORK_LOOPS, ("_robust", "_strict")):
            system, net = CERTIFIED_LOOPS[name + kind](), controller(name)
            params = load_networks()[name]["recipe"]["params_q20"]
            draw = region(system, rng)
            rate, eps, limits = F(system.rn, 2**system.m), F(system.eps), state_limits(system).values()
            for _ in range(6):
                s = [int(v * Q) for v in draw(0.999)]
                start = lyapunov(system, [F(v, Q) for v in s])
                self.assertLessEqual(start, system.c)
                for k in range(1, 40):
                    s = [int(v * Q) for v in forge_step(CLFCBF_STEP_AFF_REGISTRY, name, params, s, net.eval_q20(s))]
                    self.assertLessEqual(float(lyapunov(system, [F(v, Q) for v in s])), float(eps + rate**k * (start - eps)) * (1 + 1e-9))
                    self.assertTrue(all(abs(v) <= limit * Q for v, limit in zip(s, limits)))

    def test_machine_code_of_the_certified_controllers(self) -> None:
        for name in NETWORK_LOOPS:
            code = lower_networks_to_dual_isa_pcbm(name, (controller(name),))
            n = code["differential_vectors_checked"]
            self.assertEqual((code["ok"], code["differential_matches"]), (True, {"rv64im": n, "aarch64": n}))


class TestTrainer(unittest.TestCase):
    def setUp(self) -> None:
        r = RECIPES["plaquette4q8d"]
        self.step = plant_step("plaquette4q8d", {k.removesuffix("_q20"): v / Q for k, v in r.params_q20.items()})
        a, b = linearise(self.step, 8, 4)
        self.p = decrease_matrix(a, b, r.state_size, r.lqr_effort, r.lqr_rate)

    def test_training_stabilises_an_unstable_plant(self) -> None:
        idle = worst_ratio(self.step, self.p, 1.0, lambda s: [0.0] * 4, starts=3)
        self.assertGreater(idle, 1.0)
        nets = [train(self.step, self.p, 1.0, 5, 4, seed=3, steps=500, batch=64, effort=0.1) for _ in range(2)]
        self.assertEqual(nets[0].quantised(), nets[1].quantised())
        self.assertLess(worst_ratio(self.step, self.p, 1.0, nets[0], starts=3), 0.95)

    def test_plants_run_on_floats_and_circuits_alike(self) -> None:
        state, command = [0.1 * (i + 1) for i in range(8)], [0.3, -0.2, 0.1, 0.4]
        k = {k.removesuffix("_q20"): v / Q for k, v in RECIPES["plaquette4q8d"].params_q20.items()}
        self.assertEqual(self.step(state, command), PLANTS["plaquette4q8d"](Floats(state), k, command))

    def test_quantised_weights(self) -> None:
        w1, w2 = Policy([[0.3, -0.2]], [[1.1]]).quantised()
        self.assertTrue(all(v % 512 == 0 for m in (w1, w2) for r in m for v in r))
        # rescaling a neuron leaves the function alone
        self.assertAlmostEqual(w1[0][0] / Q * w2[0][0] / Q, 0.33, places=2)


if __name__ == "__main__":
    unittest.main()
