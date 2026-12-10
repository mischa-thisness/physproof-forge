"""Standalone CLI verifier for synthesized Track 5B duffing_cert.json bundles."""
from __future__ import annotations

import json
import pathlib
import sys

from control.q411_crown import (
    Q_WEIGHT_STEP,
    check_ball_in_domain,
    check_ball_trap,
    check_nonlinear_relu_activity,
    spec_from_dict,
    spec_sha256,
    test_passive_baseline_fails,
    tree_from_dict,
    verify_tree_exact,
)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m control.verify_cert <duffing_cert.json>", file=sys.stderr)
        sys.exit(2)
    path = pathlib.Path(sys.argv[1])
    data = json.loads(path.read_text(encoding="utf-8"))
    spec = spec_from_dict(data["spec"])
    tree = tree_from_dict(data["tree"], spec.domain)
    c_trap = int(data.get("summary", {}).get("c_trap_q20", 16384))

    assert check_ball_in_domain(spec), "check_ball_in_domain failed"
    assert check_ball_trap(spec, c_trap), f"check_ball_trap(c_trap={c_trap}) failed"
    assert verify_tree_exact(spec, spec.domain, tree), "verify_tree_exact failed"
    digest = spec_sha256(spec)
    assert digest == data["summary"]["sha256"], f"SHA-256 mismatch: {digest} != {data['summary']['sha256']}"

    passive = test_passive_baseline_fails(spec)
    assert not passive["passive_verified"], "Passive u=0 unexpectedly passed!"

    import copy
    tampered = copy.deepcopy(spec)
    tampered.controller.out_bias -= Q_WEIGHT_STEP
    assert not verify_tree_exact(tampered, tampered.domain, tree), "1-LSB bias tamper was NOT rejected!"

    relu = check_nonlinear_relu_activity(spec)
    print(json.dumps({
        "ok": True,
        "sha256": digest,
        "leaves": tree.leaf_count(),
        "depth": tree.depth(),
        "counts": tree.counts_by_kind(),
        "c_trap_q20": c_trap,
        "ball_trap_ok": True,
        "passive_u0_rejected": not passive["passive_verified"],
        "tamper_1lsb_rejected": True,
        "relu_switching_neurons": relu["switching_neurons_in_basin"],
    }, indent=2))


if __name__ == "__main__":
    main()
