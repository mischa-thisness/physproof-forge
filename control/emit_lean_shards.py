"""Emit heartbeat-balanced pure-Lean shards and Canvas2D replay JSON from duffing_cert.json."""
from __future__ import annotations

import argparse
import copy
import heapq
import json
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

# Rough upper estimate of Lean v4.37.0 `decide` heartbeats, about 2.3 to 2.5 times above
# three measured published files (Shard03: 82,777 vs 205,024; Shard07: 52,012 vs 127,243;
# Shard15: 6,180 vs 14,235; PhysProof lakefile maxHeartbeats = 500_000).
DEFAULT_MAX_HEARTBEATS_PER_SHARD: int = 200_000
HB_LEAF_INSIDE_BALL: int = 60
HB_QUAD_LYAP: int = 320
HB_MLP_LAYER_OVERHEAD: int = 40
HB_PER_MLP_NEURON: int = 90
HB_PER_MLP_MAC: int = 18
HB_CLAMP: int = 140
HB_DECREASE_BASE: int = 950
HB_SPLIT_NODE: int = 35
_DEFAULT_MLP_HB: int = 1192  # width-8 2->8->1 Q4.11 controller baseline when spec is omitted


class ShardHeartbeatBudgetError(ValueError):
    """Fail-closed error raised when Lean shard heartbeat constraints cannot be met."""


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


def estimate_mlp_heartbeats(mlp: Optional[dict]) -> int:
    """Estimate Lean kernel-reduction heartbeats for one `evalMLPAff` evaluation."""
    if mlp is None:
        return 0
    hidden = mlp.get("hidden") or []
    neurons = 0
    macs = 0
    for layer in hidden:
        bias = layer.get("bias") or []
        weights = layer.get("weights") or []
        neurons += len(bias)
        macs += sum(len(row) for row in weights)
    macs += len(mlp.get("out_weights") or [])
    return HB_MLP_LAYER_OVERHEAD * (len(hidden) + 1) + HB_PER_MLP_NEURON * neurons + HB_PER_MLP_MAC * macs


def estimate_leaf_heartbeats(kind: str, spec: Optional[dict] = None) -> int:
    """Estimate Lean `checkCertTree` reduction heartbeats for a single leaf kind."""
    if kind == "insideBall":
        return HB_LEAF_INSIDE_BALL
    nl_hb = estimate_mlp_heartbeats(spec.get("neural_lyap")) if spec is not None else 0
    if kind == "outsideSublevel":
        return HB_QUAD_LYAP + nl_hb
    if kind == "decrease":
        if spec is None:
            ctrl_hb = _DEFAULT_MLP_HB
            clamp_hb = HB_CLAMP
        else:
            ctrl_hb = estimate_mlp_heartbeats(spec.get("controller"))
            u_clamp = int((spec.get("params") or {}).get("u_clamp", 0))
            clamp_hb = HB_CLAMP if u_clamp > 0 else 0
        return HB_DECREASE_BASE + ctrl_hb + clamp_hb + 2 * nl_hb
    raise ValueError(f"Unknown CertTree leaf kind: {kind!r}")


def estimate_tree_heartbeats(node: dict, spec: Optional[dict] = None) -> int:
    """Estimate total Lean `checkCertTree` reduction heartbeats for a `CertTree` subtree."""
    k = node["kind"]
    if k in ("splitX", "splitV"):
        return HB_SPLIT_NODE + estimate_tree_heartbeats(node["left"], spec) + estimate_tree_heartbeats(
            node["right"], spec
        )
    return estimate_leaf_heartbeats(k, spec)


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


def audit_shard_heartbeat_balance(
    shards: Sequence[Dict[str, Any]],
    *,
    max_heartbeats_per_shard: int = DEFAULT_MAX_HEARTBEATS_PER_SHARD,
    expected_total_leaves: Optional[int] = None,
) -> List[str]:
    """Fail-closed audit verifying every emitted Lean shard obeys the heartbeat ceiling & leaf conservation."""
    violations: List[str] = []
    if not shards:
        return ["empty_shards: expected at least one Lean shard"]
    if isinstance(max_heartbeats_per_shard, bool) or max_heartbeats_per_shard <= 0:
        return [f"invalid_max_heartbeats_per_shard: {max_heartbeats_per_shard!r}"]

    total_leaves = 0
    for sh in shards:
        idx = sh.get("idx")
        leaves = sh.get("leaves")
        hb = sh.get("estimated_heartbeats")
        if isinstance(leaves, bool) or not isinstance(leaves, int) or leaves <= 0:
            violations.append(f"shard_{idx}_invalid_leaves: {leaves!r}")
            continue
        total_leaves += leaves
        if isinstance(hb, bool) or not isinstance(hb, int) or hb <= 0:
            violations.append(f"shard_{idx}_invalid_heartbeats: {hb!r}")
            continue
        if hb > max_heartbeats_per_shard:
            violations.append(
                f"shard_{idx}_exceeds_heartbeat_budget: {hb} > {max_heartbeats_per_shard}"
            )

    if expected_total_leaves is not None and total_leaves != expected_total_leaves:
        violations.append(
            f"leaf_count_mismatch: shards sum to {total_leaves} != expected {expected_total_leaves}"
        )
    return violations


def _annotate_subtree(node: dict, spec: Optional[dict]) -> Dict[str, Any]:
    """Single O(|T|) bottom-up pass computing leaves, decrease count, heartbeats, and max leaf cost."""
    k = node["kind"]
    if k in ("splitX", "splitV"):
        l_ann = _annotate_subtree(node["left"], spec)
        r_ann = _annotate_subtree(node["right"], spec)
        return {
            "node": node,
            "left": l_ann,
            "right": r_ann,
            "leaves": l_ann["leaves"] + r_ann["leaves"],
            "decrease_leaves": l_ann["decrease_leaves"] + r_ann["decrease_leaves"],
            "estimated_heartbeats": HB_SPLIT_NODE
            + l_ann["estimated_heartbeats"]
            + r_ann["estimated_heartbeats"],
            "max_leaf_hb": max(l_ann["max_leaf_hb"], r_ann["max_leaf_hb"]),
        }
    hb = estimate_leaf_heartbeats(k, spec)
    return {
        "node": node,
        "left": None,
        "right": None,
        "leaves": 1,
        "decrease_leaves": 1 if k == "decrease" else 0,
        "estimated_heartbeats": hb,
        "max_leaf_hb": hb,
    }


def _min_shards_for_heartbeat_cap(ann: Dict[str, Any], cap: int) -> int:
    """Exact minimum number of prefix-cut shards so every shard has `estimated_heartbeats <= cap`."""
    if ann["estimated_heartbeats"] <= cap:
        return 1
    if ann["left"] is None or ann["right"] is None:
        return 10**9
    return _min_shards_for_heartbeat_cap(ann["left"], cap) + _min_shards_for_heartbeat_cap(
        ann["right"], cap
    )


def partition_into_shards(
    root: dict,
    domain: dict,
    target_shards: int = 16,
    *,
    spec: Optional[dict] = None,
    max_heartbeats_per_shard: Optional[int] = DEFAULT_MAX_HEARTBEATS_PER_SHARD,
    balance_by: str = "heartbeats",
):
    """Partition `CertTree` into balanced shards with provably minimal max-shard heartbeats.

    When `balance_by == "heartbeats"` (default):
      1. Computes exact bottom-up heartbeat weights in O(|T|).
      2. Fails closed (`ShardHeartbeatBudgetError`) if any atomic leaf exceeds
         `max_heartbeats_per_shard`.
      3. Computes the exact minimum shard count needed to satisfy `max_heartbeats_per_shard`,
         sets `effective_target = max(target_shards, min_shards_for_cap)`, and binary-searches
         the provably minimal achievable max-shard heartbeat ceiling `M*` over root-preserving
         tree cuts.
      4. Extracts the optimal cut at `M*` and splits remaining heaviest tie-shards until
         `effective_target` shards are reached (if splittable), minimizing both peak and tail
         shard compile times.
    """
    if target_shards < 1:
        raise ValueError(f"target_shards must be >= 1, got {target_shards}")
    if balance_by not in ("heartbeats", "leaves"):
        raise ValueError(f"balance_by must be 'heartbeats' or 'leaves', got {balance_by!r}")
    if max_heartbeats_per_shard is not None and (
        isinstance(max_heartbeats_per_shard, bool) or max_heartbeats_per_shard <= 0
    ):
        raise ShardHeartbeatBudgetError(
            f"max_heartbeats_per_shard must be positive, got {max_heartbeats_per_shard!r}"
        )

    ann_root = _annotate_subtree(root, spec)
    if max_heartbeats_per_shard is not None and ann_root["max_leaf_hb"] > max_heartbeats_per_shard:
        raise ShardHeartbeatBudgetError(
            f"Single atomic leaf requires {ann_root['max_leaf_hb']} heartbeats, exceeding "
            f"max_heartbeats_per_shard={max_heartbeats_per_shard}"
        )

    if balance_by == "heartbeats":
        if max_heartbeats_per_shard is not None:
            min_needed = _min_shards_for_heartbeat_cap(ann_root, max_heartbeats_per_shard)
            effective_target = max(target_shards, min_needed)
            hi = min(ann_root["estimated_heartbeats"], max_heartbeats_per_shard)
        else:
            effective_target = target_shards
            hi = ann_root["estimated_heartbeats"]

        lo = ann_root["max_leaf_hb"]
        while lo < hi:
            mid = (lo + hi) // 2
            if _min_shards_for_heartbeat_cap(ann_root, mid) <= effective_target:
                hi = mid
            else:
                lo = mid + 1
        opt_cap = lo

        # Build prefix tree cut at provably optimal threshold `opt_cap`
        frontier_entries: List[Dict[str, Any]] = []

        def build_cut(ann: Dict[str, Any], box: dict) -> Dict[str, Any]:
            if ann["estimated_heartbeats"] <= opt_cap or ann["left"] is None:
                entry: Dict[str, Any] = {
                    "ann": ann,
                    "node": ann["node"],
                    "box": box,
                    "leaves": ann["leaves"],
                    "decrease_leaves": ann["decrease_leaves"],
                    "estimated_heartbeats": ann["estimated_heartbeats"],
                }
                frontier_entries.append(entry)
                return entry
            n = ann["node"]
            lb, rb = split_box(box, n["kind"], n["mid"])
            return {
                "ann": ann,
                "node": n,
                "box": box,
                "leaves": ann["leaves"],
                "decrease_leaves": ann["decrease_leaves"],
                "estimated_heartbeats": ann["estimated_heartbeats"],
                "split": {
                    "kind": n["kind"],
                    "mid": n["mid"],
                    "left": build_cut(ann["left"], lb),
                    "right": build_cut(ann["right"], rb),
                },
            }

        skeleton_root = build_cut(ann_root, domain)

        # Refine heaviest splittable frontier shards up to `effective_target` to tighten tail shards too
        heap: List[Tuple[int, int, int, Dict[str, Any]]] = []
        seq = 0
        for item in frontier_entries:
            if item["ann"]["left"] is not None:
                seq += 1
                heapq.heappush(heap, (-item["estimated_heartbeats"], -item["leaves"], seq, item))

        cur_shards = len(frontier_entries)
        while heap and cur_shards < effective_target:
            _, _, _, item = heapq.heappop(heap)
            ann = item["ann"]
            n = ann["node"]
            lb, rb = split_box(item["box"], n["kind"], n["mid"])
            left_ann = ann["left"]
            right_ann = ann["right"]
            left_item: Dict[str, Any] = {
                "ann": left_ann,
                "node": left_ann["node"],
                "box": lb,
                "leaves": left_ann["leaves"],
                "decrease_leaves": left_ann["decrease_leaves"],
                "estimated_heartbeats": left_ann["estimated_heartbeats"],
            }
            right_item: Dict[str, Any] = {
                "ann": right_ann,
                "node": right_ann["node"],
                "box": rb,
                "leaves": right_ann["leaves"],
                "decrease_leaves": right_ann["decrease_leaves"],
                "estimated_heartbeats": right_ann["estimated_heartbeats"],
            }
            item["split"] = {"kind": n["kind"], "mid": n["mid"], "left": left_item, "right": right_item}
            cur_shards += 1
            for child in (left_item, right_item):
                if child["ann"]["left"] is not None:
                    seq += 1
                    heapq.heappush(heap, (-child["estimated_heartbeats"], -child["leaves"], seq, child))
    else:
        # Legacy leaf-count greedy splitting (still enforcing max_heartbeats_per_shard if set)
        root_entry: Dict[str, Any] = {
            "ann": ann_root,
            "node": ann_root["node"],
            "box": domain,
            "leaves": ann_root["leaves"],
            "decrease_leaves": ann_root["decrease_leaves"],
            "estimated_heartbeats": ann_root["estimated_heartbeats"],
        }
        skeleton_root = root_entry
        frontier: List[Dict[str, Any]] = [root_entry]
        while True:
            over_cap_idx = -1
            if max_heartbeats_per_shard is not None:
                worst_hb = max_heartbeats_per_shard
                for i, item in enumerate(frontier):
                    if item["ann"]["left"] is not None and item["estimated_heartbeats"] > worst_hb:
                        worst_hb, over_cap_idx = item["estimated_heartbeats"], i
            if over_cap_idx >= 0:
                best_idx = over_cap_idx
            elif len(frontier) < target_shards:
                best_idx, best_leaves = -1, 1
                for i, item in enumerate(frontier):
                    if item["ann"]["left"] is not None and item["leaves"] > best_leaves:
                        best_leaves, best_idx = item["leaves"], i
            else:
                break
            if best_idx < 0:
                break
            item = frontier.pop(best_idx)
            ann = item["ann"]
            n = ann["node"]
            lb, rb = split_box(item["box"], n["kind"], n["mid"])
            left_ann = ann["left"]
            right_ann = ann["right"]
            left_item = {
                "ann": left_ann,
                "node": left_ann["node"],
                "box": lb,
                "leaves": left_ann["leaves"],
                "decrease_leaves": left_ann["decrease_leaves"],
                "estimated_heartbeats": left_ann["estimated_heartbeats"],
            }
            right_item = {
                "ann": right_ann,
                "node": right_ann["node"],
                "box": rb,
                "leaves": right_ann["leaves"],
                "decrease_leaves": right_ann["decrease_leaves"],
                "estimated_heartbeats": right_ann["estimated_heartbeats"],
            }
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
        shards.append(
            {
                "idx": idx,
                "box": entry["box"],
                "node": entry["node"],
                "leaves": entry["leaves"],
                "decrease_leaves": entry["decrease_leaves"],
                "estimated_heartbeats": entry["estimated_heartbeats"],
            }
        )
        return {"kind": "shard", "idx": idx, "box": entry["box"]}

    return number_dfs(skeleton_root), shards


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
    data: dict,
    out_dir: pathlib.Path,
    target_shards: int = 16,
    c_trap: int = 16384,
    *,
    max_heartbeats_per_shard: int = DEFAULT_MAX_HEARTBEATS_PER_SHARD,
    balance_by: str = "heartbeats",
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

    skel, shards = partition_into_shards(
        tree,
        spec["domain"],
        target_shards=target_shards,
        spec=spec,
        max_heartbeats_per_shard=max_heartbeats_per_shard,
        balance_by=balance_by,
    )
    hb_violations = audit_shard_heartbeat_balance(
        shards,
        max_heartbeats_per_shard=max_heartbeats_per_shard,
        expected_total_leaves=int(summary["leaves"]),
    )
    if hb_violations:
        raise ShardHeartbeatBudgetError(
            f"Refusing to emit Lean shards: heartbeat balance audit failed: {hb_violations}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("Shard*.lean"):
        old.unlink()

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

    tag_width = max(2, len(str(len(shards) - 1)))
    for sh in shards:
        tag = f"{sh['idx']:0{tag_width}d}"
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
            return f"{sp}shardTree{s['idx']:0{tag_width}d}"
        nxt = min(ind + 2, 20)
        return f"{sp}.{s['kind']} {fmt_int(s['mid'])}\n{' ' * nxt}({fmt_skel_tree(s['left'], nxt).lstrip()})\n{' ' * nxt}({fmt_skel_tree(s['right'], nxt).lstrip()})"

    def fmt_skel_proof(s: dict, ind: int = 2) -> str:
        sp = " " * ind
        if s["kind"] == "shard":
            return f"{sp}shard{s['idx']:0{tag_width}d}_ok"
        lemma = "checkCertTree_splitX_iff" if s["kind"] == "splitX" else "checkCertTree_splitV_iff"
        nxt = min(ind + 2, 20)
        return (
            f"{sp}({lemma} ..).mpr\n"
            f"{' ' * nxt}⟨by decide,\n"
            f"{' ' * nxt} {fmt_skel_proof(s['left'], nxt).lstrip()},\n"
            f"{' ' * nxt} {fmt_skel_proof(s['right'], nxt).lstrip()}⟩"
        )

    imports = "\n".join(
        f"import PhysProof.Targets.NeuralControl.DuffingCert.Shard{i:0{tag_width}d}" for i in range(len(shards))
    )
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

    shard_hbs = [int(sh["estimated_heartbeats"]) for sh in shards]
    max_hb = max(shard_hbs)
    min_hb = min(shard_hbs)
    return {
        "shards": len(shards),
        "leaves": summary["leaves"],
        "sample_box": sample_box,
        "c_trap": c_trap,
        "max_heartbeats_per_shard": max_heartbeats_per_shard,
        "max_shard_heartbeats": max_hb,
        "min_shard_heartbeats": min_hb,
        "total_estimated_heartbeats": sum(shard_hbs),
        "heartbeat_imbalance_ratio": round(max_hb / max(1, min_hb), 3),
        "shard_summaries": [
            {
                "idx": sh["idx"],
                "leaves": sh["leaves"],
                "decrease_leaves": sh["decrease_leaves"],
                "estimated_heartbeats": sh["estimated_heartbeats"],
            }
            for sh in shards
        ],
    }


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Emit heartbeat-balanced sharded Lean 4 files and optional web replay JSON.")
    ap.add_argument("cert_json_pos", nargs="?", type=pathlib.Path, default=None, help="Certificate JSON path")
    ap.add_argument("out_dir_pos", nargs="?", type=pathlib.Path, default=None, help="Output Lean directory")
    ap.add_argument("--cert", dest="cert_flag", type=pathlib.Path, default=None, help="Certificate JSON path")
    ap.add_argument("--out-lean", dest="out_lean_flag", type=pathlib.Path, default=None, help="Output Lean directory")
    ap.add_argument("--shards", type=int, default=16, help="Minimum target shard count (default: 16)")
    ap.add_argument(
        "--max-heartbeats",
        type=int,
        default=DEFAULT_MAX_HEARTBEATS_PER_SHARD,
        help=f"Hard per-shard Lean heartbeat budget (default: {DEFAULT_MAX_HEARTBEATS_PER_SHARD})",
    )
    ap.add_argument(
        "--balance-by",
        choices=("heartbeats", "leaves"),
        default="heartbeats",
        help="Shard balancing objective (default: heartbeats)",
    )
    ap.add_argument("--c-trap", type=int, default=16384, help="Origin ball trap sublevel in Q20 (default: 16384 = 1/64)")
    ap.add_argument("--out-web", "--web-json", dest="web_json", type=pathlib.Path, default=None, help="Optional web replay JSON output path")
    args = ap.parse_args(argv)

    cert_json = args.cert_flag or args.cert_json_pos
    out_dir = args.out_lean_flag or args.out_dir_pos
    if cert_json is None or out_dir is None:
        ap.error("both certificate JSON (--cert or positional) and output directory (--out-lean or positional) are required")

    data = json.loads(cert_json.read_text(encoding="utf-8"))
    info = emit_all_lean(
        data,
        out_dir,
        target_shards=args.shards,
        c_trap=args.c_trap,
        max_heartbeats_per_shard=args.max_heartbeats,
        balance_by=args.balance_by,
    )
    print(
        f"[emit] Emitted {info['shards']} shards ({info['leaves']} leaves, "
        f"max_hb={info['max_shard_heartbeats']}/{info['max_heartbeats_per_shard']}, "
        f"imbalance={info['heartbeat_imbalance_ratio']}x) into {out_dir}"
    )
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
