"""The `.bdag` exporter refuses what the format cannot hold instead of changing the proof term."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from forge.bdag_exporter import export_ndjson_to_bdag


def _export(expr: dict[str, object], *extra: dict[str, object], mode: str = "full") -> bytes:
    lines = [
        {"in": 1, "str": {"pre": 0, "str": "T"}},
        *extra,
        {"ie": 0, "sort": 0},
        {"ie": 1, **expr},
        {"thm": {"name": 1, "levelParams": [], "type": 0, "value": 1}},
    ]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.ndjson"
        p.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
        return export_ndjson_to_bdag(p, mode=mode)[0]


class TestBdagExact(unittest.TestCase):
    def test_nat_literal_is_exact_or_refused(self) -> None:
        self.assertIn((2**64 - 1).to_bytes(8, "little"), _export({"natVal": str(2**64 - 1)}))
        for mode in ("full", "pruned"):
            with self.assertRaisesRegex(ValueError, "64 bits"):
                _export({"natVal": str(2**64 + 5)}, mode=mode)

    def test_string_literal_is_exact_or_refused(self) -> None:
        self.assertIn(b"a" * 65535, _export({"strVal": "a" * 65535}))
        for text in ("a" * 65536, "\u00e9" * 32768):
            with self.assertRaisesRegex(ValueError, "65536 bytes"):
                _export({"strVal": text})

    def test_unknown_kinds_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "mdata"):
            _export({"mdata": {"expr": 0, "data": []}})
        with self.assertRaisesRegex(ValueError, "other"):
            _export({"sort": 1}, {"il": 1, "other": 0})

    def test_name_number_over_64_bits_is_refused(self) -> None:
        big = {"in": 2, "num": {"pre": 1, "i": 2**64}}
        with self.assertRaisesRegex(ValueError, "64 bits"):
            _export({"const": {"name": 2, "us": []}}, big)


if __name__ == "__main__":
    unittest.main()
