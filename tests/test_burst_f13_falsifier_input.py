"""The falsifier hook snaps float vectors under 'w' and names unreadable input as such."""
from __future__ import annotations

import unittest

from forge import falsifier_sim_hook as fsh


def _probe(family: str, params: dict[str, object]) -> dict[str, object]:
    result = fsh.falsify_before_prove(
        fsh.SpeculativeObligation(
            obligation_id="OBL_F13", family=family, candidate_params=params, description="input test"
        ),
        verify_kernels=False,
    )
    assert result["should_invoke_prover"] is True and result["saved_prover_budget"] is False
    return result


BELL = [0.577, 0.0, 0.0, 0.0, 0.577, 0.0, 0.0, 0.0, 0.577]


class TestFalsifierInput(unittest.TestCase):
    def test_float_vector_is_snapped_under_every_key(self) -> None:
        for vec in (BELL, [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]):
            for key in ("w", "psi"):
                res = _probe("werner_holevo_renyi5", {key: vec})
                self.assertEqual(res["status"], fsh.STATUS_CLASS_C_UNVERIFIED, key)
                self.assertEqual(list(res["witness"]["w"]), [1, 0, 0, 0, 1, 0, 0, 0, 1])

    def test_unreadable_input_has_its_own_status(self) -> None:
        for family, params in (
            ("yoshida4_stability", {"hnum": 31, "h_den": 16}),
            ("yoshida4_stability", {"h_num": "31", "h_den": 16}),
            ("yoshida4_stability", {"h_num": 31, "h_den": 0}),
            ("yoshida4_stability", {"h": "fast"}),
            ("yoshida4_stability", {"h": float("nan")}),
            ("loewner_square", {"A": [[1.0]], "B": [[1.0]], "v": [1.0, 0.0]}),
            ("loewner_square", {"A": 1.0, "B": 2.0, "v": 3.0}),
            ("i3322_ceiling", {"dim": 15, "c_angles": [0.0] * 3}),
            ("kirkwood_dirac", {"rho": [1.0, 0.0]}),
            ("werner_holevo_renyi5", {"vector": BELL}),
            ("werner_holevo_renyi5", {"w": BELL[:8]}),
            ("werner_holevo_renyi5", {"w": ["1"] * 9}),
        ):
            with self.subTest(family=family, params=params):
                self.assertEqual(_probe(family, params)["status"], fsh.STATUS_INVALID_INPUT)

    def test_real_search_without_result_keeps_its_status(self) -> None:
        for family, params in (
            ("yoshida4_stability", {"h_num": 1, "h_den": 1}),
            ("yoshida4_stability", {"h": 1.0}),
            ("werner_holevo_renyi5", {"w": [1, 0, 0, 0, 0, 0, 0, 0, 0]}),
            ("werner_holevo_renyi5", {"w": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}),
        ):
            with self.subTest(family=family, params=params):
                self.assertEqual(_probe(family, params)["status"], fsh.STATUS_NO_COUNTEREXAMPLE)


if __name__ == "__main__":
    unittest.main()
