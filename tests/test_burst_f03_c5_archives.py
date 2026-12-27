"""C5: archives without parsed shots, the diamond bound, and the values stated in the witness."""
from __future__ import annotations

import importlib.util
import io
import json
import math
import sys
import tarfile
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from typing import Any
from unittest import mock

from campaigns import c5_qpu_shots as c5


def _osiris(fidelity: float = 0.9, **more: Any) -> dict[str, Any]:
    return {
        "status": "empirical_parsed",
        "arm_a_fidelity": fidelity,
        "arm_a_unduplicated_shots": 300,
        "arm_a_shots_per_basis": 100,
        "hp002_unique_job_shots": 1200,
        **more,
    }


def _bundle(osiris: dict[str, Any], **others: dict[str, Any]) -> dict[str, Any]:
    archives = {"24031814": {"metrics": osiris}, **{k.lstrip("z"): v for k, v in others.items()}}
    return c5.synthesize_c5_witness_bundle({"archives": archives})


class TestZeroSampleGuard(unittest.TestCase):
    def test_every_archive_with_zero_shots_is_refused_when_it_states_metrics(self) -> None:
        for zid, metrics in (
            (17817109, {"n_shots_total": 0, "hoeffding_eps_1e4": 2.2, "max_connected_corr_by_distance": {}}),
            (14641262, {"n_shots": 0, "defect_bias_exc_abs": 0.0}),
            (23339851, {"n_shots_total": 0, "p1_min": 0.5, "p1_max": 0.5, "kl_to_mixed_bits_range": [0.0, 0.0]}),
            (20768087, {"status": "checksum_verified_only", "n_syndrome_bits": 0, "mean_syndrome_bit_rate": 0.1}),
        ):
            with self.subTest(zid=zid), self.assertRaisesRegex(ValueError, "c5_zero_sample_.*vacuity"):
                c5.validate_c5_archive_metrics(zid, metrics)

    def test_zero_shots_must_say_so_in_the_status(self) -> None:
        for zid, key in ((17817109, "n_shots_total"), (14641262, "n_shots"), (23339851, "n_shots_total")):
            with self.subTest(zid=zid):
                with self.assertRaisesRegex(ValueError, "c5_zero_sample_status_mismatch"):
                    c5.validate_c5_archive_metrics(zid, {key: 0})
                c5.validate_c5_archive_metrics(zid, {key: 0, "status": "checksum_verified_only"})
                c5.validate_c5_archive_metrics(zid, {key: 100, "status": "empirical_parsed"})

    def test_an_archive_without_metrics_is_not_counted_as_parsed(self) -> None:
        self.assertEqual(_bundle(_osiris(), z17817109={})["archives_empirically_parsed_count"], 1)


class TestWitness(unittest.TestCase):
    def test_diamond_bound_is_not_clipped_at_one(self) -> None:
        for fidelity in (0.4, 0.55, 0.9):
            with self.subTest(fidelity=fidelity):
                w = _bundle(_osiris(fidelity))["ibm_pauli_diamond_dual_witness"]
                eps = c5.hoeffding_3basis_bell_fidelity_slack(100, delta=1e-4)
                self.assertTrue(w["dual_feasible"])
                self.assertGreaterEqual(w["diamond_upper_float"], min(2.0, 2 * (1 - fidelity + eps)) - 1e-9)

    def test_circuit_layout_comes_from_the_records(self) -> None:
        budget = _bundle(_osiris())["ibm_pauli_diamond_dual_witness"]["arm_a_shot_budget"]
        for key in ("job_id", "n_blocks", "n_circuits_arm_a", "shots_per_circuit"):
            self.assertIsNone(budget[key], key)
        parsed = _osiris(hp002_job_id="job", arm_a_n_circuits=6, arm_a_shots_per_circuit=50)
        budget = _bundle(parsed)["ibm_pauli_diamond_dual_witness"]["arm_a_shot_budget"]
        self.assertEqual(
            [budget[k] for k in ("job_id", "n_blocks", "n_circuits_arm_a", "shots_per_circuit")], ["job", 2, 6, 50]
        )
        with self.assertRaisesRegex(ValueError, "c5_arm_circuit_shot_mismatch"):
            _bundle(_osiris(arm_a_n_circuits=9, arm_a_shots_per_circuit=2048))

    def test_attribution_carries_the_time_it_was_made(self) -> None:
        with mock.patch.object(c5.time, "gmtime", return_value=(2027, 1, 2, 3, 4, 5, 5, 2, 0)):
            self.assertEqual(c5.build_c5_attribution_manifest({})["generated_utc"], "2027-01-02T03:04:05Z")
        self.assertEqual(c5.build_c5_attribution_manifest({}, generated_utc="t")["generated_utc"], "t")


class _TouchOnLoad:
    def __init__(self, path: str) -> None:
        self.path = path

    def __reduce__(self) -> tuple[Any, ...]:
        return (open, (self.path, "w"))


@unittest.skipUnless(importlib.util.find_spec("numpy"), "the remote handlers need numpy")
class TestRemoteHandlers(unittest.TestCase):
    """Runs the archive handlers of the embedded Colab script on small local files."""

    def setUp(self) -> None:
        import numpy  # noqa: F401  loaded before the patch below, which would unload it again

        tmp = tempfile.TemporaryDirectory(prefix="pp-f03-")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        body = c5.build_c5_colab_shell_script().split("<<'PY'\n", 1)[1].split("\nhandlers = {", 1)[0]
        self.remote: dict[str, Any] = {}
        with mock.patch.dict(sys.modules, {"h5py": types.ModuleType("h5py")}):
            exec(compile(body, "<c5_remote>", "exec"), self.remote)
        self.remote["WORK"] = self.tmp

    def _tgz(self, files: dict[str, bytes]) -> Path:
        path = self.tmp / "a.tgz"
        with tarfile.open(path, "w:gz") as tf:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        return path

    def _aquila(self, shots: list[tuple[list[int], list[int]]]) -> dict[str, Any]:
        path = self.tmp / "run.json"
        rows = [{"shotResult": {"preSequence": pre, "postSequence": post}} for pre, post in shots]
        path.write_text(json.dumps({"measurements": rows}), encoding="utf-8")
        return self.remote["analyze_14641262"](path)

    def test_archives_without_shots_are_only_checksum_verified(self) -> None:
        empty_zip = self.tmp / "a.zip"
        zipfile.ZipFile(empty_zip, "w").close()
        for zid, metrics in (
            (17817109, self.remote["analyze_17817109"](empty_zip)),
            (14641262, self._aquila([])),
            (23339851, self.remote["analyze_23339851"](self._tgz({"readme.txt": b"x"}))),
        ):
            with self.subTest(zid=zid):
                self.assertEqual(metrics["status"], "checksum_verified_only")
                c5.validate_c5_archive_metrics(zid, metrics)

    def test_correlator_bias_compares_the_same_atom_pair(self) -> None:
        # Atom 0 is never loaded. Atoms 1 and 2 are always loaded and fully correlated, atom 3 is independent.
        shots = []
        for i in range(400):
            a, b = i % 2, (i // 2) % 2
            shots.append(([0, 1, 1, 1], [0, a, a, b]))
        got = self._aquila(shots)
        self.assertEqual(got["status"], "empirical_parsed")
        self.assertEqual(got["max_nn_correlator_bias_unmasked_vs_masked"], 0.0)

    def test_pickled_arrays_are_never_loaded(self) -> None:
        import numpy as np

        marker = self.tmp / "ran"
        evil, good = io.BytesIO(), io.BytesIO()
        np.savez(evil, x=np.array([_TouchOnLoad(str(marker))] * 200, dtype=object))
        np.savez(good, x=np.array([0, 1, 1, 1] * 50))
        got = self.remote["analyze_23339851"](self._tgz({"a.npz": evil.getvalue(), "b.npz": good.getvalue()}))
        self.assertFalse(marker.exists())
        self.assertEqual((got["n_pickled_arrays_refused"], got["n_shots_total"], got["p1_max"]), (1, 200, 0.75))
        self.assertTrue(math.isfinite(got["hoeffding_eps_1e4"]))


if __name__ == "__main__":
    unittest.main()
