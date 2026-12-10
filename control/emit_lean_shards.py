"""Emit balanced pure-Lean shards and Canvas2D replay JSON from a synthesized duffing_cert.json."""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
from typing import Any, Dict, List, Optional, Tuple

from control.q411_crown import (
    DyadicMLP,
    Q_WEIGHT_STEP,
    check_ball_in_domain,
    check_ball_trap,
    check_leaf_path,
    spec_from_dict,
    tree_from_dict,
    verify_tree_exact,
)


def fmt_int(n: int) -> str:
    return f"({n})" if n < 0 else str(n)


def fmt_int_list(xs: List[int], indent: str = "    ") -> str:
    items = [str(x) for x in xs]
    lines: List[str] = []
    cur = "["
    for i, it in enumerate(items):
        sep = "" if i == 0 else ", "
        if len(indent) + len(cur) + len(sep) + len(it) + 2 > 96:
            lines.append(indent + cur + ",")
            cur = " " + it
        else:
            cur += sep + it
    lines.append(indent + cur + "]")
    return "\n".join(lines)


def fmt_qbox1(b: dict) -> str:
    return f"⟨{fmt_int(b['lo'])}, {fmt_int(b['hi'])}⟩"


def fmt_qbox2(b: dict) -> str:
    return f"⟨{fmt_qbox1(b['x'])}, {fmt_qbox1(b['v'])}⟩"


def count_leaves(node: dict) -> int:
    if node["kind"] in ("splitX", "splitV"):
        return count_leaves(node["left"]) + count_leaves(node["right"])
    return 1


def split_box(box: dict, kind: str, mid: int) -> Tuple[dict, dict]:
    if kind == "splitX":
        return (
            {"x": {"lo": box["x"]["lo"], "hi": mid}, "v": box["v"]},
            {"x": {"lo": mid, "hi": box["x"]["hi"]}, "v": box["v"]},
        )
    return (
        {"x": box["x"], "v": {"lo": box["v"]["lo"], "hi": mid}},
        {"x": box["x"], "v": {"lo": mid, "hi": box["v"]["hi"]}},
    )


def partition_into_shards(root: dict, domain: dict, target_shards: int = 16):
    frontier: List[Dict[str, Any]] = [{"node": root, "box": domain, "leaves": count_leaves(root)}]
    skeleton = {"ref": frontier[0]}

    while len(frontier) < target_shards:
        best_idx, best_leaves = -1, 1
        for i, item in enumerate(frontier):
            if item["node"]["kind"] in ("splitX", "splitV") and item["leaves"] > best_leaves:
                best_leaves, best_idx = item["leaves"], i
        if best_idx < 0:
            break
        item = frontier.pop(best_idx)
        n = item["node"]
        lb, rb = split_box(item["box"], n["kind"], n["mid"])
        left_item = {"node": n["left"], "box": lb, "leaves": count_leaves(n["left"])}
        right_item = {"node": n["right"], "box": rb, "leaves": count_leaves(n["right"])}
        item["split"] = {"kind": n["kind"], "mid": n["mid"], "left": left_item, "right": right_item}
        frontier.extend([left_item, right_item])

    shards: List[Dict[str, Any]] = []

    def number_dfs(entry: Dict[str, Any]) -> dict:
        if "split" in entry:
            sp = entry["split"]
            return {
                "kind": sp["kind"],
                "mid": sp["mid"],
                "box": entry["box"],
                "left": number_dfs(sp["left"]),
                "right": number_dfs(sp["right"]),
            }
        idx = len(shards)
        shards.append({"idx": idx, "box": entry["box"], "node": entry["node"], "leaves": entry["leaves"]})
        return {"kind": "shard", "idx": idx, "box": entry["box"]}

    return number_dfs(skeleton["ref"]), shards


def flatten_leaves_for_web(node: dict, box: dict, scale: float = 1048576.0) -> List[list]:
    """Emit compact [xLo, xHi, vLo, vHi, kindCode] list (0=ball, 1=outside, 2=decrease)."""
    out: List[list] = []
    kind_map = {"insideBall": 0, "outsideSublevel": 1, "decrease": 2}

    def dfs(n: dict, b: dict):
        k = n["kind"]
        if k in ("splitX", "splitV"):
            lb, rb = split_box(b, k, n["mid"])
            dfs(n["left"], lb)
            dfs(n["right"], rb)
        else:
            out.append([
                round(b["x"]["lo"] / scale, 5),
                round(b["x"]["hi"] / scale, 5),
                round(b["v"]["lo"] / scale, 5),
                round(b["v"]["hi"] / scale, 5),
                kind_map[k],
            ])

    dfs(node, box)
    return out


def find_representative_decrease_path(node: dict, box: dict, target_x: int = -450000, target_v: int = 200000):
    best = None

    def dfs(n: dict, b: dict, path: List[Tuple[str, int]]):
        nonlocal best
        if n["kind"] == "decrease":
            cx = (b["x"]["lo"] + b["x"]["hi"]) // 2
            cv = (b["v"]["lo"] + b["v"]["hi"]) // 2
            dist = (cx - target_x) ** 2 + (cv - target_v) ** 2
            if best is None or dist < best[0]:
                best = (dist, list(path), b)
        elif n["kind"] == "splitX":
            lb, rb = split_box(b, "splitX", n["mid"])
            dfs(n["left"], lb, path + [("xLeft", n["mid"])])
            dfs(n["right"], rb, path + [("xRight", n["mid"])])
        elif n["kind"] == "splitV":
            lb, rb = split_box(b, "splitV", n["mid"])
            dfs(n["left"], lb, path + [("vLeft", n["mid"])])
            dfs(n["right"], rb, path + [("vRight", n["mid"])])

    dfs(node, box, [])
    assert best is not None
    return best[1], best[2]


def fmt_cert_tree(node: dict, indent: int = 2) -> str:
    sp = " " * indent
    k = node["kind"]
    if k in ("insideBall", "outsideSublevel", "decrease"):
        return f"{sp}.{k}"
    if node["left"]["kind"] not in ("splitX", "splitV") and node["right"]["kind"] not in ("splitX", "splitV"):
        line = f"{sp}.{k} {fmt_int(node['mid'])} .{node['left']['kind']} .{node['right']['kind']}"
        if len(line) <= 98:
            return line
    nxt = min(indent + 2, 24)
    l_str = fmt_cert_tree(node["left"], nxt).lstrip()
    r_str = fmt_cert_tree(node["right"], nxt).lstrip()
    return f"{sp}.{k} {fmt_int(node['mid'])}\n{' ' * nxt}({l_str})\n{' ' * nxt}({r_str})"


def _fmt_mlp_defs(prefix: str, mlp: dict) -> Tuple[str, str]:
    blocks: List[str] = []
    layer_names: List[str] = []
    for idx, layer in enumerate(mlp["hidden"]):
        lname = f"{prefix}Layer{idx}"
        layer_names.append(lname)
        rows_str = ",\n".join(fmt_int_list(row, "      ") for row in layer["weights"])
        bias_str = fmt_int_list(layer["bias"], "    ")
        blocks.append(
            f"def {lname} : DyadicLayer where\n"
            f"  weights := [\n{rows_str}\n  ]\n"
            f"  bias :=\n{bias_str}"
        )
    out_w_str = fmt_int_list(mlp["out_weights"], "    ")
    hidden_list_str = "[" + ", ".join(layer_names) + "]"
    blocks.append(
        f"def {prefix} : DyadicMLP where\n"
        f"  hidden := {hidden_list_str}\n"
        f"  outWeights :=\n{out_w_str}\n"
        f"  outBias := {fmt_int(mlp['out_bias'])}"
    )
    return "\n\n".join(blocks), prefix


def emit_all_lean(
    data: dict, out_dir: pathlib.Path, target_shards: int = 16, c_trap: int = 16384
) -> dict:
    spec, tree, summary = data["spec"], data["tree"], data["summary"]
    spec_obj = spec_from_dict(spec)
    tree_obj = tree_from_dict(tree, spec_obj.domain)

    sample_path, sample_box = find_representative_decrease_path(tree, spec["domain"])
    tightest_path = [(str(k), int(m)) for k, m in summary["tightest_path"]]

    # Fail-closed pre-emission soundness & negative-control verification
    if not check_ball_in_domain(spec_obj):
        raise ValueError("Refusing to emit Lean shards: check_ball_in_domain failed")
    if not check_ball_trap(spec_obj, c_trap):
        raise ValueError(f"Refusing to emit Lean shards: check_ball_trap(c_trap={c_trap}) failed")
    if not verify_tree_exact(spec_obj, spec_obj.domain, tree_obj):
        raise ValueError("Refusing to emit Lean shards: verify_tree_exact failed")
    if not check_leaf_path(spec_obj, sample_path):
        raise ValueError("Refusing to emit Lean shards: sample_path failed check_leaf_path")
    if not check_leaf_path(spec_obj, tightest_path):
        raise ValueError("Refusing to emit Lean shards: tightest_path failed check_leaf_path")

    tampered_spec = copy.deepcopy(spec_obj)
    tampered_spec.controller.out_bias -= Q_WEIGHT_STEP
    if check_leaf_path(tampered_spec, tightest_path):
        raise ValueError("Refusing to emit Lean shards: 1-LSB bias tamper was NOT rejected on tightest_path")

    passive_spec = copy.deepcopy(spec_obj)
    passive_spec.controller = DyadicMLP(hidden=[], out_weights=[], out_bias=0)
    if check_leaf_path(passive_spec, tightest_path):
        raise ValueError("Refusing to emit Lean shards: passive u=0 was NOT rejected on tightest_path")

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("Shard*.lean"):
        old.unlink()

    skel, shards = partition_into_shards(tree, spec["domain"], target_shards=target_shards)

    p, c, q = spec["params"], spec["controller"], spec["quad_lyap"]
    ctrl_defs_str, ctrl_name = _fmt_mlp_defs("duffingController", c)
    nl = spec.get("neural_lyap")
    if nl is not None:
        nl_defs_str, nl_name = _fmt_mlp_defs("duffingNeuralLyap", nl)
        mlp_defs_section = f"{ctrl_defs_str}\n\n{nl_defs_str}"
        neural_lyap_field = f"some {nl_name}"
    else:
        mlp_defs_section = ctrl_defs_str
        neural_lyap_field = "none"

    path_str = ",\n    ".join(f".{kind} {fmt_int(mid)}" for kind, mid in sample_path)
    tight_str = ",\n    ".join(f".{kind} {fmt_int(mid)}" for kind, mid in tightest_path)

    (out_dir / "Spec.lean").write_text(f"""import PhysProof.Targets.NeuralControl.KernelReplay.CertTree
import PhysProof.Util.AssertPureKernel

/-! Track 5B Duffing Q4.11 Spec — Verified Q4.11 controller, quadratic Lyapunov, and spot-check. -/

namespace PhysProof.NeuralControl.DuffingCert

open PhysProof.NeuralControl.KernelReplay

def duffingSpecSha256 : String :=
  "{summary['sha256']}"

{mlp_defs_section}

def duffingSpec : LyapCertSpec where
  params := ⟨{fmt_int(p['h'])}, {fmt_int(p['h_half'])}, {fmt_int(p['gamma'])}, {fmt_int(p['u_clamp'])}⟩
  controller := {ctrl_name}
  quadLyap := ⟨{fmt_int(q['p11'])}, {fmt_int(q['p12'])}, {fmt_int(q['p22'])}⟩
  neuralLyap := {neural_lyap_field}
  domain := {fmt_qbox2(spec['domain'])}
  ball := {fmt_qbox2(spec['ball'])}
  sublevelC := {fmt_int(spec['sublevel_c'])}
  eta := {fmt_int(spec['eta'])}

def duffingSamplePath : List SplitStep :=
  [
    {path_str}
  ]

def duffingTightestPath : List SplitStep :=
  [
    {tight_str}
  ]

def duffingTampered1LSBSpec : LyapCertSpec :=
  {{ duffingSpec with
    controller := {{ {ctrl_name} with outBias := {ctrl_name}.outBias - qWeightStep }} }}

def duffingPassiveSpec : LyapCertSpec :=
  {{ duffingSpec with controller := zeroMLP }}

theorem duffingSpec_valid : checkBallInDomain duffingSpec = true := by
  decide

theorem duffing_ball_trap_ok : checkBallTrap duffingSpec {fmt_int(c_trap)} = true := by
  decide

theorem duffing_leaf_spot_check : checkLeafPath duffingSpec duffingSamplePath = true := by
  decide

theorem duffing_tightest_leaf_ok : checkLeafPath duffingSpec duffingTightestPath = true := by
  decide

theorem duffing_1lsb_tamper_rejected :
    checkLeafPath duffingTampered1LSBSpec duffingTightestPath = false := by
  decide

theorem duffing_passive_u0_rejected :
    checkLeafPath duffingPassiveSpec duffingTightestPath = false := by
  decide

assert_pure_kernel duffingSpec_valid
assert_pure_kernel duffing_ball_trap_ok
assert_pure_kernel duffing_leaf_spot_check
assert_pure_kernel duffing_tightest_leaf_ok
assert_pure_kernel duffing_1lsb_tamper_rejected
assert_pure_kernel duffing_passive_u0_rejected

end PhysProof.NeuralControl.DuffingCert
""", encoding="utf-8")

    for sh in shards:
        tag = f"{sh['idx']:02d}"
        (out_dir / f"Shard{tag}.lean").write_text(f"""import PhysProof.Targets.NeuralControl.DuffingCert.Spec
import PhysProof.Util.AssertPureKernel

/-! Track 5B Duffing Cert Shard {tag} — Pure-kernel CROWN BaB discharge for region {tag}. -/

namespace PhysProof.NeuralControl.DuffingCert

open PhysProof.NeuralControl.KernelReplay

def shardBox{tag} : QBox2 :=
  {fmt_qbox2(sh['box'])}

def shardTree{tag} : CertTree :=
{fmt_cert_tree(sh['node'], indent=2)}

theorem shard{tag}_ok : checkCertTree duffingSpec shardBox{tag} shardTree{tag} = true := by
  decide

assert_pure_kernel shard{tag}_ok

end PhysProof.NeuralControl.DuffingCert
""", encoding="utf-8")

    def fmt_skel_tree(s: dict, ind: int = 2) -> str:
        sp = " " * ind
        if s["kind"] == "shard":
            return f"{sp}shardTree{s['idx']:02d}"
        nxt = min(ind + 2, 20)
        return f"{sp}.{s['kind']} {fmt_int(s['mid'])}\n{' ' * nxt}({fmt_skel_tree(s['left'], nxt).lstrip()})\n{' ' * nxt}({fmt_skel_tree(s['right'], nxt).lstrip()})"

    def fmt_skel_proof(s: dict, ind: int = 2) -> str:
        sp = " " * ind
        if s["kind"] == "shard":
            return f"{sp}shard{s['idx']:02d}_ok"
        lemma = "checkCertTree_splitX_iff" if s["kind"] == "splitX" else "checkCertTree_splitV_iff"
        nxt = min(ind + 2, 20)
        return (
            f"{sp}({lemma} ..).mpr\n"
            f"{' ' * nxt}⟨by decide,\n"
            f"{' ' * nxt} {fmt_skel_proof(s['left'], nxt).lstrip()},\n"
            f"{' ' * nxt} {fmt_skel_proof(s['right'], nxt).lstrip()}⟩"
        )

    imports = "\n".join(f"import PhysProof.Targets.NeuralControl.DuffingCert.Shard{i:02d}" for i in range(len(shards)))
    (out_dir / "Assembly.lean").write_text(f"""{imports}
import PhysProof.Util.AssertPureKernel

/-! Track 5B Duffing Cert Assembly — Zero-Mathlib composition of sharded CROWN subtrees. -/

namespace PhysProof.NeuralControl.DuffingCert

open PhysProof.NeuralControl.KernelReplay

def duffingCertTree : CertTree :=
{fmt_skel_tree(skel, 2)}

theorem duffing_cert_tree_ok :
    checkCertTree duffingSpec duffingSpec.domain duffingCertTree = true :=
{fmt_skel_proof(skel, 2)}

theorem duffing_cert_leaf_count : duffingCertTree.leafCount = {summary['leaves']} := by
  rfl

assert_pure_kernel duffing_cert_tree_ok
assert_pure_kernel duffing_cert_leaf_count

end PhysProof.NeuralControl.DuffingCert
""", encoding="utf-8")

    (out_dir / "Theorem.lean").write_text(f"""import PhysProof.Targets.NeuralControl.DuffingCert.Assembly
import PhysProof.Targets.NeuralControl.RealBridge
import PhysProof.Util.AssertPureKernel

/-! Track 5B Duffing Practical Stability — Headline theorem linking Q4.11 CROWN cert to `ℝ`. -/

namespace PhysProof.NeuralControl.DuffingCert

open PhysProof.NeuralControl
open PhysProof.NeuralControl.KernelReplay

theorem duffing_neural_zoh_practical_stability (z0 : ℝ × ℝ)
    (hdom : MemBox2 duffingSpec.domain z0.1 z0.2)
    (hsub : lyapFn duffingSpec z0 ≤ toReal duffingSpec.sublevelC) :
    (∀ j : ℕ,
      let zj := (closedLoopStep duffingSpec)^[j] z0
      MemBox2 duffingSpec.domain zj.1 zj.2 ∧
        lyapFn duffingSpec zj ≤ toReal duffingSpec.sublevelC) ∧
    (∃ k : ℕ,
      MemBox2 duffingSpec.ball ((closedLoopStep duffingSpec)^[k] z0).1
        ((closedLoopStep duffingSpec)^[k] z0).2 ∧
      ∀ j ≥ k,
        let zj := (closedLoopStep duffingSpec)^[j] z0
        MemBox2 duffingSpec.domain zj.1 zj.2 ∧
          lyapFn duffingSpec zj ≤ toReal {fmt_int(c_trap)}) :=
  zoh_practical_stability_all_time duffingSpec duffingCertTree {fmt_int(c_trap)} duffingSpec_valid
    duffing_cert_tree_ok duffing_ball_trap_ok z0 hdom hsub

assert_pure_kernel duffing_neural_zoh_practical_stability

end PhysProof.NeuralControl.DuffingCert
""", encoding="utf-8")

    return {"shards": len(shards), "leaves": summary["leaves"], "sample_box": sample_box, "c_trap": c_trap}


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Emit sharded Lean 4 files and optional web replay JSON.")
    ap.add_argument("cert_json_pos", nargs="?", type=pathlib.Path, default=None, help="Certificate JSON path")
    ap.add_argument("out_dir_pos", nargs="?", type=pathlib.Path, default=None, help="Output Lean directory")
    ap.add_argument("--cert", dest="cert_flag", type=pathlib.Path, default=None, help="Certificate JSON path")
    ap.add_argument("--out-lean", dest="out_lean_flag", type=pathlib.Path, default=None, help="Output Lean directory")
    ap.add_argument("--shards", type=int, default=16, help="Target shard count (default: 16)")
    ap.add_argument("--c-trap", type=int, default=16384, help="Origin ball trap sublevel in Q20 (default: 16384 = 1/64)")
    ap.add_argument("--out-web", "--web-json", dest="web_json", type=pathlib.Path, default=None, help="Optional web replay JSON output path")
    args = ap.parse_args(argv)

    cert_json = args.cert_flag or args.cert_json_pos
    out_dir = args.out_lean_flag or args.out_dir_pos
    if cert_json is None or out_dir is None:
        ap.error("both certificate JSON (--cert or positional) and output directory (--out-lean or positional) are required")

    data = json.loads(cert_json.read_text(encoding="utf-8"))
    info = emit_all_lean(data, out_dir, target_shards=args.shards, c_trap=args.c_trap)
    print(f"[emit] Emitted {info['shards']} shards ({info['leaves']} leaves) into {out_dir}")
    if args.web_json is not None:
        leaves_flat = flatten_leaves_for_web(data["tree"], data["spec"]["domain"])
        web_bundle = {
            "version": 1,
            "sha256": data["summary"]["sha256"],
            "leaves_count": data["summary"]["leaves"],
            "depth": data["summary"]["depth"],
            "counts": data["summary"]["counts"],
            "params": data["spec"]["params"],
            "quad_lyap": data["spec"]["quad_lyap"],
            "controller": data["spec"]["controller"],
            "domain": data["spec"]["domain"],
            "ball": data["spec"]["ball"],
            "sublevel_c": data["spec"]["sublevel_c"],
            "c_trap_q20": info["c_trap"],
            "eta": data["spec"]["eta"],
            "sample_box": info["sample_box"],
            "tightest_box": data["summary"]["tightest_box"],
            "relu_activity": data["summary"]["relu_activity"],
            "passive_baseline": data["summary"]["passive_baseline"],
            "cells": leaves_flat,
        }
        args.web_json.parent.mkdir(parents=True, exist_ok=True)
        args.web_json.write_text(json.dumps(web_bundle, separators=(",", ":")), encoding="utf-8")
        print(f"[emit] Wrote web replay JSON {args.web_json} ({args.web_json.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
