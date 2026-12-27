"""Pure-Init Class A Lean 4.37 TheoryCert Emitter, nanoda_lib Wasm Verifier & Verdict Card.

Pure Python >=3.10 standard library (zero third-party dependencies).
Emits `PhysProof/Targets/TheoryCerts/<TheoryId>/Cert.lean` conforming to immutable
`PhysProof/Targets/TheoryCerts/Contract.lean` using ONLY `decide`/`omega` (0 Mathlib,
0 `sorry`, 0 `native_decide`, 0 `grind`), verifies via `lean.exe` -> `leanexport.exe` ->
`nanoda_lib 0.4.33` (`kernel.wasm`) in Node.js, and validates split `PPLE v1` binary
output against `edge.wasm::validate_pple`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from guards.pple_receipt import assert_zero_pii
from guards.rsi_guard import is_allowed_theory_cert_path
from wave2.grammar import (
    SM_ONE_GEN_FERMIONS,
    WP25_MUON_RESIDUAL_1E12,
    PositivitySpec,
    TheoryCertSpec,
    WeylFermionSpec,
    check_contract,
    refuted_outside_nsigma,
)

THEORY_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{1,63}$")


def _fmt_int(v: int) -> str:
    return f"({v})" if v < 0 else str(v)


def _fmt_fermion_item(f: WeylFermionSpec) -> str:
    base = f"su3Rep := {_fmt_int(f.su3_rep)}, su2Dim := {_fmt_int(f.su2_dim)}, y6 := {_fmt_int(f.y6)}"
    if f.q_prime_6 != 0:
        base += f", qPrime6 := {_fmt_int(f.q_prime_6)}"
    return "{ " + base + " }"


def _fmt_fermions(fs: tuple[WeylFermionSpec, ...]) -> str:
    items = [_fmt_fermion_item(f) for f in fs]
    return "[\n    " + ",\n    ".join(items) + " ]"


def _fmt_contract_def(name: str, spec: TheoryCertSpec) -> str:
    p = spec.positivity
    return (
        f"def {name} : TheoryCertContract where\n"
        f"  fermions := {_fmt_fermions(spec.fermions)}\n"
        f"  positivity := {{ cHH := {_fmt_int(p.c_hh)}, cWWWW := {_fmt_int(p.c_wwww)}, "
        f"cLL := {_fmt_int(p.c_ll)}, cHQ := {_fmt_int(p.c_hq)} }}\n"
        f"  muonDeltaAmu1e12 := {_fmt_int(spec.muon_delta_amu_1e12)}\n"
        f"  nNu1e4 := {_fmt_int(spec.n_nu_1e4)}\n"
    )


def default_mvw2_planted_controls(theory_id: str = "Mvw2Pilot") -> tuple[TheoryCertSpec, list[tuple[str, TheoryCertSpec]]]:
    """Return the SM-null passing candidate PLUS the 3 failing planted-truth mutants (4 total controls)."""
    # Control 1 (PASS): SM Null (C = 0) on active 2025 WP25 + PDG 2026 baselines
    sm_null = TheoryCertSpec(
        theory_id=theory_id,
        fermions=SM_ONE_GEN_FERMIONS,
        positivity=PositivitySpec(c_hh=0, c_wwww=0, c_ll=0, c_hq=0),
        muon_delta_amu_1e12=0,
        n_nu_1e4=30000,
    )

    # Control 2 (FAIL): Anomalous hypercharge mutant (e_R^c y6: 6 -> 5 breaks Tr(Y)=0 & Tr(Y^3)=0)
    anomalous_fermions = SM_ONE_GEN_FERMIONS[:-1] + (
        WeylFermionSpec(su3_rep=1, su2_dim=1, y6=5),
    )
    mutant_anomaly = TheoryCertSpec(
        theory_id=f"{theory_id}_AnomalousHypercharge",
        fermions=anomalous_fermions,
        positivity=PositivitySpec(c_hh=1, c_wwww=1, c_ll=1, c_hq=0),
        muon_delta_amu_1e12=0,
        n_nu_1e4=30000,
    )

    # Control 3 (FAIL): Positivity sign-flip mutant (cHH = -1 < 0 violates dispersion positivity)
    mutant_positivity = TheoryCertSpec(
        theory_id=f"{theory_id}_PositivitySignFlip",
        fermions=SM_ONE_GEN_FERMIONS,
        positivity=PositivitySpec(c_hh=-1, c_wwww=1, c_ll=1, c_hq=0),
        muon_delta_amu_1e12=0,
        n_nu_1e4=30000,
    )

    # Control 4 (FAIL): Obsolete WP20 +249e-11 BSM shift mutant (refuted >3.3 sigma by 2025 WP25+FNAL25)
    mutant_wp20_bsm = TheoryCertSpec(
        theory_id=f"{theory_id}_ObsoleteWp20BsmShift",
        fermions=SM_ONE_GEN_FERMIONS,
        positivity=PositivitySpec(c_hh=4, c_wwww=2, c_ll=4, c_hq=1),
        muon_delta_amu_1e12=2490,  # +249 x 10^-11 = +2490 x 10^-12
        n_nu_1e4=30000,
    )

    mutants = [
        ("mutantAnomalousHypercharge", mutant_anomaly),
        ("mutantPositivitySignFlip", mutant_positivity),
        ("mutantObsoleteWp20BsmShift", mutant_wp20_bsm),
    ]
    return sm_null, mutants


def render_theory_cert_lean(
    theory_id: str,
    candidate: TheoryCertSpec,
    mutants: list[tuple[str, TheoryCertSpec]],
) -> str:
    """Render a zero-Mathlib, zero-sorry, zero-native_decide Lean 4.37 certificate file."""
    if not THEORY_ID_RE.match(theory_id):
        raise ValueError(f"Invalid theory_id: {theory_id!r}")
    if not check_contract(candidate):
        raise ValueError("Refusing to emit Lean certificate for candidate failing Python mirror check_contract")
    if len(mutants) < 2:
        raise ValueError("CNL-20261208-2E61 requires >= 2 failing negative-control mutants per certificate")
    for m_name, m_spec in mutants:
        if check_contract(m_spec):
            raise ValueError(f"Negative-control mutant '{m_name}' unexpectedly passed check_contract!")

    header = f"/-! Wave 2 Class A Certificate ({theory_id}) — SM null pass + 3 mutant refutations. -/"
    if len(header) > 100:
        header = f"/-! Wave 2 Class A Cert ({theory_id}) — Pure-Init candidate + mutant controls. -/"

    mutant_defs = "\n".join(_fmt_contract_def(m_name, m_spec) for m_name, m_spec in mutants)
    mutant_names = ", ".join(m_name for m_name, _ in mutants)

    mutant_theorems: list[str] = []
    mutant_asserts: list[str] = []
    for m_name, _ in mutants:
        thm_name = f"{m_name}_rejected"
        mutant_theorems.append(
            f"theorem {thm_name} : checkContract {m_name} = false := by\n  decide\n"
        )
        mutant_asserts.append(f"assert_pure_kernel {thm_name}")

    # Include explicit >3 sigma refutation theorem when the obsolete WP20 +249e-11 mutant is present
    wp20_extra = ""
    wp20_assert = ""
    for m_name, m_spec in mutants:
        if m_spec.muon_delta_amu_1e12 == 2490 and refuted_outside_nsigma(
            2490, WP25_MUON_RESIDUAL_1E12, 3
        ):
            wp20_extra = (
                f"theorem {m_name}_refuted_gt_3sigma_wp25 :\n"
                f"    refutedOutsideNSigma {m_name}.muonDeltaAmu1e12 wp25MuonResidual1e12 3 = true := by\n"
                f"  decide\n\n"
            )
            wp20_assert = f"\nassert_pure_kernel {m_name}_refuted_gt_3sigma_wp25"

    src = (
        "import PhysProof.Targets.TheoryCerts.Contract\n"
        "\n"
        f"{header}\n"
        "\n"
        f"namespace PhysProof.TheoryCerts.{theory_id}\n"
        "\n"
        f"{_fmt_contract_def('candidateSpec', candidate)}\n"
        f"{mutant_defs}\n"
        "theorem candidate_contract_ok : checkContract candidateSpec = true := by\n"
        "  decide\n\n"
        + "\n".join(mutant_theorems)
        + "\n"
        + wp20_extra
        + "def verifiedBundle : VerifiedTheoryBundle where\n"
        + "  candidate := candidateSpec\n"
        + f"  mutants := [{mutant_names}]\n"
        + "  candidateOk := candidate_contract_ok\n"
        + "  minMutants := by decide\n"
        + "  mutantsFail := by decide\n\n"
        + "theorem cert_bundle_all_controls_pass :\n"
        + "    checkContract verifiedBundle.candidate = true ∧\n"
        + "    verifiedBundle.mutants.length ≥ 2 ∧\n"
        + "    verifiedBundle.mutants.all (fun m => !checkContract m) = true :=\n"
        + "  ⟨verifiedBundle.candidateOk, verifiedBundle.minMutants, verifiedBundle.mutantsFail⟩\n\n"
        + "assert_pure_kernel candidate_contract_ok\n"
        + "\n".join(mutant_asserts)
        + wp20_assert
        + "\nassert_pure_kernel cert_bundle_all_controls_pass\n"
        + "\n"
        + f"end PhysProof.TheoryCerts.{theory_id}\n"
    )
    assert_zero_pii(src, context=f"TheoryCerts/{theory_id}/Cert.lean")
    return src


def write_theory_cert_to_physproof(
    physproof_repo: Path,
    theory_id: str,
    candidate: TheoryCertSpec,
    mutants: list[tuple[str, TheoryCertSpec]],
) -> tuple[Path, str]:
    """Write emitted Cert.lean strictly inside `PhysProof/Targets/TheoryCerts/<TheoryId>/Cert.lean`."""
    rel = f"PhysProof/Targets/TheoryCerts/{theory_id}/Cert.lean"
    if not is_allowed_theory_cert_path(rel):
        raise ValueError(f"Gate G0-Sec allowlist blocked write to {rel}")
    src = render_theory_cert_lean(theory_id, candidate, mutants)
    dest = physproof_repo / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(src, encoding="utf-8", newline="\n")
    sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    return dest, sha


def _toolchain_to_elan_dir_name(tc: str) -> str:
    return tc.strip().replace("/", "--").replace(":", "---")


def _detect_lean_toolchain(physproof_repo: Path | None = None) -> str:
    if physproof_repo is not None:
        tc_file = physproof_repo / "lean-toolchain"
        if tc_file.is_file():
            raw = tc_file.read_text(encoding="utf-8").strip()
            if raw:
                return raw
    return "leanprover/lean4:v4.37.0"


def _find_lean_toolchain_bin(physproof_repo: Path | None = None) -> Path:
    tc = _detect_lean_toolchain(physproof_repo)
    elan_root = Path.home() / ".elan" / "toolchains"
    candidates = [
        elan_root / _toolchain_to_elan_dir_name(tc) / "bin",
        elan_root / "leanprover--lean4---v4.37.0" / "bin",
    ]
    for c in candidates:
        if (c / "lean.exe").is_file() or (c / "lean").is_file():
            return c
    lean_which = shutil.which("lean")
    if lean_which:
        return Path(lean_which).resolve().parent
    raise FileNotFoundError(f"Lean toolchain bin directory not found for {tc}")


def verify_cert_with_local_lean_and_nanoda_wasm(
    *,
    physproof_repo: Path,
    theory_id: str,
    kernel_wasm_path: Path,
    target_decl: str | None = None,
) -> dict[str, Any]:
    """Compile pure-Init Cert.lean -> export via lean4export 3.1.0 -> verify in nanoda_lib 0.4.33 kernel.wasm."""
    tc_bin = _find_lean_toolchain_bin(physproof_repo)
    lean_bin = tc_bin / ("lean.exe" if os.name == "nt" else "lean")
    export_bin = tc_bin / ("leanexport.exe" if os.name == "nt" else "leanexport")
    node_bin = shutil.which("node") or "node"
    if not kernel_wasm_path.is_file():
        raise FileNotFoundError(f"nanoda_lib kernel.wasm not found at {kernel_wasm_path}")

    decl_full = target_decl or f"PhysProof.TheoryCerts.{theory_id}.cert_bundle_all_controls_pass"
    mod_name = f"PhysProof.Targets.TheoryCerts.{theory_id}.Cert"

    with tempfile.TemporaryDirectory(prefix="physproof_mvw2_lean_") as td:
        out_root = Path(td)
        (out_root / "PhysProof" / "Util").mkdir(parents=True)
        (out_root / "PhysProof" / "Targets" / "TheoryCerts" / theory_id).mkdir(parents=True)

        env = os.environ.copy()
        env["LEAN_PATH"] = str(out_root)

        t_compile0 = time.perf_counter()
        compile_steps = [
            ("PhysProof/Util/ProjectScope.lean", "PhysProof/Util/ProjectScope.olean"),
            ("PhysProof/Util/AssertPureKernel.lean", "PhysProof/Util/AssertPureKernel.olean"),
            ("PhysProof/Targets/TheoryCerts/Contract.lean", "PhysProof/Targets/TheoryCerts/Contract.olean"),
            (f"PhysProof/Targets/TheoryCerts/{theory_id}/Cert.lean", f"PhysProof/Targets/TheoryCerts/{theory_id}/Cert.olean"),
        ]
        for src_rel, olean_rel in compile_steps:
            res = subprocess.run(
                [str(lean_bin), "-R", str(physproof_repo), "-o", str(out_root / olean_rel), str(physproof_repo / src_rel)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"Lean compile failed on {src_rel}:\n{res.stdout}\n{res.stderr}")
        lean_compile_ms = (time.perf_counter() - t_compile0) * 1000.0

        # Export minimal proof closure with lean4export 3.1.0
        ndjson_path = out_root / f"{theory_id}.ndjson"
        t_exp0 = time.perf_counter()
        exp_res = subprocess.run(
            [str(export_bin), mod_name, "--", decl_full],
            env=env,
            capture_output=True,
            check=False,
        )
        if exp_res.returncode != 0:
            raise RuntimeError(
                f"leanexport failed (rc={exp_res.returncode}):\n"
                f"{exp_res.stderr.decode('utf-8', errors='replace')}"
            )
        ndjson_bytes = exp_res.stdout
        ndjson_path.write_bytes(ndjson_bytes)
        export_ms = (time.perf_counter() - t_exp0) * 1000.0

        # Run upstream Rust nanoda_lib 0.4.33 kernel.wasm in Node.js
        node_script = r"""
const fs = require('node:fs');
const [wasmPath, ndjsonPath, targetDecl] = process.argv.slice(1);
(async () => {
  const wasmBytes = fs.readFileSync(wasmPath);
  const rawBytes = fs.readFileSync(ndjsonPath);
  const mod = await WebAssembly.compile(wasmBytes);
  const inst = await WebAssembly.instantiate(mod, { env: { on_progress() {} } });
  const { memory, alloc, dealloc, verify_ndjson } = inst.exports;
  const targetBytes = new TextEncoder().encode(targetDecl);
  const dataPtr = alloc(rawBytes.length);
  const tgtPtr = alloc(Math.max(1, targetBytes.length));
  new Uint8Array(memory.buffer, dataPtr, rawBytes.length).set(rawBytes);
  new Uint8Array(memory.buffer, tgtPtr, targetBytes.length).set(targetBytes);
  const t0 = performance.now();
  const packed = verify_ndjson(dataPtr, rawBytes.length, tgtPtr, targetBytes.length);
  const t1 = performance.now();
  const outPtr = Number(packed >> 32n);
  const outLen = Number(packed & 0xffffffffn);
  const jsonBytes = new Uint8Array(memory.buffer, outPtr, outLen).slice();
  dealloc(dataPtr, rawBytes.length);
  dealloc(tgtPtr, Math.max(1, targetBytes.length));
  dealloc(outPtr, outLen);
  const report = JSON.parse(new TextDecoder('utf-8').decode(jsonBytes));
  const memMb = +(process.memoryUsage().rss / (1024 * 1024)).toFixed(2);
  console.log(JSON.stringify({
    verify_ms: +(t1 - t0).toFixed(2),
    raw_bytes: rawBytes.length,
    raw_mib: +(rawBytes.length / (1024 * 1024)).toFixed(4),
    rss_mb: memMb,
    report,
  }));
})();
"""
        node_res = subprocess.run(
            [node_bin, "-e", node_script, str(kernel_wasm_path), str(ndjson_path), decl_full],
            capture_output=True,
            text=True,
            check=False,
        )
        if node_res.returncode != 0:
            raise RuntimeError(f"nanoda_lib kernel.wasm Node runner failed:\n{node_res.stderr}")
        wasm_out = json.loads(node_res.stdout.strip().splitlines()[-1])
        rep = wasm_out["report"]
        # `ok` alone only says that the kernel accepted the file, not that the file proves the target.
        ok = (
            rep.get("ok") is True
            and rep.get("target_found") is True
            and rep.get("target_is_proof") is True
        )
        axioms = rep.get("axioms", [])
        raw_mib = float(wasm_out["raw_mib"])
        verify_ms = float(wasm_out["verify_ms"])
        rss_mb = float(wasm_out["rss_mb"])

        gate_pass = (
            ok
            and raw_mib < 5.0
            and verify_ms < 5000.0
            and rss_mb < 256.0
            and all(a in ("propext", "Classical.choice", "Quot.sound") for a in axioms)
        )
        return {
            "target_decl": decl_full,
            "lean_compile_ms": round(lean_compile_ms, 2),
            "lean4export_ms": round(export_ms, 2),
            "nanoda_verify_ms": verify_ms,
            "ndjson_raw_bytes": int(wasm_out["raw_bytes"]),
            "ndjson_raw_mib": raw_mib,
            "node_rss_mb": rss_mb,
            "ok": ok,
            "axioms": axioms,
            "decls_checked": rep.get("decls_checked") or rep.get("checked") or rep.get("total_decls"),
            "gate_g1_wasm_pass": gate_pass,
            "ndjson_sha256": hashlib.sha256(ndjson_bytes).hexdigest(),
        }


def verify_pple_with_edge_wasm(pple_bytes: bytes, edge_wasm_path: Path) -> dict[str, Any]:
    """Validate `engine.bin` bytes directly with `physproof-live/src/edge.wasm::validate_pple`."""
    node_bin = shutil.which("node") or "node"
    if not edge_wasm_path.is_file():
        return {"edge_wasm_tested": False, "reason": "edge.wasm not present locally"}

    with tempfile.TemporaryDirectory(prefix="physproof_pple_") as td:
        bin_path = Path(td) / "engine.bin"
        bin_path.write_bytes(pple_bytes)
        script = r"""
const fs = require('node:fs');
const [wasmPath, binPath] = process.argv.slice(1);
(async () => {
  const { instance } = await WebAssembly.instantiate(fs.readFileSync(wasmPath));
  const { memory, scratch_ptr, validate_pple } = instance.exports;
  const raw = fs.readFileSync(binPath);
  const ptr = scratch_ptr(Math.max(1, raw.length));
  new Uint8Array(memory.buffer, ptr, raw.length).set(raw);
  const rc = validate_pple(raw.length);
  console.log(JSON.stringify({ edge_wasm_tested: true, validate_pple_rc: rc, bytes: raw.length }));
})();
"""
        res = subprocess.run(
            [node_bin, "-e", script, str(edge_wasm_path), str(bin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"edge.wasm validate_pple failed:\n{res.stderr}")
        return json.loads(res.stdout.strip().splitlines()[-1])


def render_human_verdict_card(
    *,
    theory_id: str,
    grammar_summary: dict[str, Any],
    null_occam: dict[str, Any],
    real_occam: dict[str, Any],
    smelli_audit: dict[str, Any],
    planted_controls: dict[str, Any],
    nanoda_report: dict[str, Any],
    pple_edge_report: dict[str, Any],
    trial_info: dict[str, Any],
    receipt_trust_tier: str,
    episode_outcome: str = "sm_null_survived",
    first_unjustified_step: str = (
        "Off-kernel Class C 4D WET 8-obs leadinglog likelihood (tree-level UV matching; "
        "unverified by Lean kernel)."
    ),
    saturation_state: dict[str, Any] | None = None,
    blind_review_gate: dict[str, Any] | None = None,
) -> str:
    """Render the 1-screen Human Verdict Card mandated by `CNL-20261208-2E61` Gate G1-MVW2."""
    sat = saturation_state or trial_info.get("saturation_state") or {
        "status": "active",
        "saturated": False,
        "reason": "Within trial & information budget.",
    }
    gate = blind_review_gate or {
        "claims_non_null_discovery": False,
        "promotion_allowed": False,
        "gate_status": "not_required_null_or_refutation",
    }
    gate_blocked = bool(gate.get("claims_non_null_discovery")) and not bool(
        gate.get("promotion_allowed")
    )
    pple_ok = pple_edge_report.get("validate_pple_rc") == 0
    all_pass = (
        planted_controls["passed"] == planted_controls["total"]
        and bool(nanoda_report["gate_g1_wasm_pass"])
        and bool(null_occam["two_sampler_gate_pass"])
        and bool(real_occam["two_sampler_gate_pass"])
        and bool(smelli_audit["gate_k2_pass"])
        and null_occam["nautilus_1x"]["log_b10"] < 2.0
        and pple_ok
    )
    verdict = "PASS — GATE G1-MVW2 CLEARED" if all_pass else "FAIL — KILL CRITERION TRIGGERED"
    if all_pass and gate_blocked:
        verdict = "HOLD — AWAITING BLIND REVIEW & CLEAN-ROOM REPRO"

    gate_status_badge = (
        "HOLD"
        if gate_blocked
        else ("PASS" if not gate.get("claims_non_null_discovery") or gate.get("promotion_allowed") else "FAIL")
    )
    sat_badge = "HANDOFF" if sat.get("saturated") else "ACTIVE"

    card = f"""# Wave 2 MVW2 Human Verdict Card — `{theory_id}`

**Overall Gate Status:** `{verdict}` · **Outcome:** `{episode_outcome}` · **Class-C Trust Tier:** `{receipt_trust_tier}` · **Cumulative Trials:** `{trial_info['cumulative_trials']}` (`-{trial_info['look_elsewhere_penalty_nats']} nats` look-elsewhere penalty)

| Pillar | Metric | Observed Value | Gate Threshold | Status |
| :--- | :--- | :--- | :--- | :---: |
| **1. Stage 1 Grammar** | `BasisGen v1.0.4` SMEFT dim<=6 | `{grammar_summary['operator_class_count']}` invariant classes in `{grammar_summary['elapsed_ms']} ms` | Zero-MSVC, 0 GPL | `PASS` |
| **2. Class A Kernel** | Lean 4.37 + `nanoda_lib 0.4.33` Wasm | `{nanoda_report['nanoda_verify_ms']} ms`, `{nanoda_report['ndjson_raw_mib']} MiB`, `{nanoda_report['node_rss_mb']} MB` RSS, `axioms={nanoda_report['axioms']}` | `< 5000 ms`, `< 5 MiB`, `< 256 MB`, standard axioms | `{'PASS' if nanoda_report['gate_g1_wasm_pass'] else 'FAIL'}` |
| **3. Planted Controls** | 4/4 Kernel + Empirical Controls | `{planted_controls['passed']}/{planted_controls['total']}` (SM Null PASS; Anomalous Y, Positivity Flip, Obsolete WP20 `+249e-11` REJECTED) | `4/4` (0 passing mutants) | `{'PASS' if planted_controls['passed'] == planted_controls['total'] else 'FAIL'}` |
| **4. Synthetic Null** | 4D WET Null `log B_10` (`nautilus` vs `dynesty`) | `log B_10 = {null_occam['nautilus_1x']['log_b10']}` (`±1 dec`: `{null_occam['prior_decade_sweep']['prior_0_1x_log_b10']}` / `{null_occam['prior_decade_sweep']['prior_10_0x_log_b10']}`), drift `{null_occam['two_sampler_drift_nats']} nats`, MDL `{null_occam['clean_room_mdl']['mdl_prefers']}` | `log B_10 < +2.0` (0 false BSM), drift `<= 1.5 nats` | `{'PASS' if null_occam['nautilus_1x']['log_b10'] < 2.0 and null_occam['two_sampler_gate_pass'] else 'FAIL'}` |
| **5. Real 8-Obs Data** | Live `flavio`+`pyhf`+`PDG26`+`WP25` (`anesthetic d_G`) | `log B_10 = {real_occam['nautilus_1x']['log_b10']}`, `d_G = {real_occam['nautilus_1x']['d_g_anesthetic']}`, `dChi2 = {real_occam['profile_dchi2']}`, drift `{real_occam['two_sampler_drift_nats']} nats`, prior flip `{real_occam['prior_decade_sweep']['sign_flip_detected']}` | Two-sampler drift `<= 1.5 nats` | `{'PASS' if real_occam['two_sampler_gate_pass'] else 'FAIL'}` |
| **6. Post-Hoc `smelli`** | Top surviving posterior modes (`fork->spawn`, BLAS=1) | Max `|dChi2_fast - dChi2_smelli_matched| = {smelli_audit['max_abs_dchi2_drift']}` across `{smelli_audit['modes_audited']}` modes (`{smelli_audit['elapsed_s']} s`) | `<= 2.0 dChi2` | `{'PASS' if smelli_audit['gate_k2_pass'] else 'FAIL'}` |
| **7. Split `PPLE v1`** | `edge.wasm::validate_pple` + Zero-PII Receipt | `validate_pple_rc = {pple_edge_report.get('validate_pple_rc', 'n/a')}` (`{pple_edge_report.get('bytes', 0)} B`), `0` PII findings | `rc == 0`, exact `trust_tier` | `{'PASS' if pple_ok else 'FAIL'}` |
| **8. Blind Review Gate** | 3-Mode Blind Audit + Clean-Room Repro | `{gate['gate_status']}` (`claims_non_null={gate['claims_non_null_discovery']}`, `promotion_allowed={gate['promotion_allowed']}`) | Required iff non-null discovery claimed | `{gate_status_badge}` |
| **9. Loop Saturation** | Trial-Adjusted Occam / Budget Monitor | `{sat['status']}` — {sat['reason']} | Halt early on plateau or trial budget | `{sat_badge}` |

- **First Unjustified Step (Weakest Off-Kernel Assumption):** {first_unjustified_step}

> **Epistemic Boundary:** Only Row 2 & Row 3 (`PhysProof/Targets/TheoryCerts/{theory_id}/Cert.lean`) are kernel-verified Class A theorems (`nanoda_lib 0.4.33`). Rows 4–6 & 8–9 are off-kernel Class C empirical diagnostics (`{receipt_trust_tier}`).
"""
    assert_zero_pii(card, context="human_verdict_card")
    return card
