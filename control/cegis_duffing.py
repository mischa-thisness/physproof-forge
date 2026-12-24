"""GPU PyTorch Quantize-Before-Verify CEGIS trainer for dissipative ZOH 2D double-well Duffing.

Optional opt-in `room=control` live streaming is disabled by default and hard-throttled to
<= 0.2 Hz with diff-skipping and explicit `UNVERIFIED / CANDIDATE` badges until kernel-checked.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time
import urllib.request
from dataclasses import asdict
from typing import Optional

from control.q411_crown import (
    Q_SCALE,
    DuffingZOHParams,
    DyadicLayer,
    DyadicMLP,
    LyapCertSpec,
    QBox1,
    QBox2,
    QuadLyap,
    build_cert_tree,
    check_ball_in_domain,
    check_ball_trap,
    check_nonlinear_relu_activity,
    quantize_q4_11,
    spec_sha256,
    test_passive_baseline_fails,
    tighten_eta_and_audit,
    to_real,
    tree_to_dict,
    verify_tree_exact,
)
from guards.saturation import CegisSaturationMonitor


class ThrottledControlStreamer:
    """Opt-in <= 0.2 Hz diff-skipped live CEGIS telemetry emitter for physproof-live room=control."""

    def __init__(self, stream_url: Optional[str], token: Optional[str], min_interval_s: float = 5.0):
        self.url = stream_url
        self.token = token
        self.min_interval_s = max(5.0, min_interval_s)
        self._last_sent_at = 0.0
        self._last_payload = ""

    def emit(self, frame: dict, force: bool = False) -> None:
        if not self.url or not self.token:
            return
        now = time.monotonic()
        if not force and (now - self._last_sent_at) < self.min_interval_s:
            return
        body = json.dumps(frame, sort_keys=True, separators=(",", ":"))
        if not force and body == self._last_payload:
            return
        req = urllib.request.Request(
            self.url,
            data=body.encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.token}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=5):
                pass
            self._last_sent_at = now
            self._last_payload = body
        except Exception:
            pass


def train_and_verify_cegis(
    width: int = 8,
    h_float: float = 0.0625,
    gamma_float: float = 0.9921875,
    u_clamp_float: float = 4.0,
    domain_x: float = 0.75,
    domain_v: float = 1.0,
    ball_r: float = 0.0625,
    sublevel_c_float: float = 0.50,
    eta_float: float = 0.00015,
    seed: int = 13,
    cegis_rounds: int = 10,
    steps_per_round: int = 1000,
    max_leaves: int = 4096,
    saturation_patience: int = 3,
    saturation_out: Optional[dict] = None,
    streamer: Optional[ThrottledControlStreamer] = None,
):
    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    h_int = int(round(h_float * Q_SCALE))
    h_half_int = h_int // 2
    gamma_int = int(round(gamma_float * Q_SCALE))
    u_clamp_int = int(round(u_clamp_float * Q_SCALE))
    params = DuffingZOHParams(h=h_int, h_half=h_half_int, gamma=gamma_int, u_clamp=u_clamp_int)
    dom_x_i = int(round(domain_x * Q_SCALE))
    dom_v_i = int(round(domain_v * Q_SCALE))
    ball_i = int(round(ball_r * Q_SCALE))
    domain = QBox2(QBox1(-dom_x_i, dom_x_i), QBox1(-dom_v_i, dom_v_i))
    ball = QBox2(QBox1(-ball_i, ball_i), QBox1(-ball_i, ball_i))
    sublevel_c_int = int(round(sublevel_c_float * Q_SCALE))
    eta_int = int(round(eta_float * Q_SCALE))

    h_t, hh_t, g_t, uc_t = to_real(h_int), to_real(h_half_int), to_real(gamma_int), to_real(u_clamp_int)

    class ControllerAndLyap(nn.Module):
        def __init__(self, w: int):
            super().__init__()
            self.fc1 = nn.Linear(2, w)
            self.fc2 = nn.Linear(w, 1)
            nn.init.uniform_(self.fc1.weight, -0.5, 0.5)
            nn.init.uniform_(self.fc1.bias, -0.3, 0.3)
            nn.init.uniform_(self.fc2.weight, -0.5, 0.5)
            nn.init.zeros_(self.fc2.bias)
            self.l11_raw = nn.Parameter(torch.tensor(math.log(math.exp(1.2) - 1.0)))
            self.l21 = nn.Parameter(torch.tensor(0.25))
            self.l22_raw = nn.Parameter(torch.tensor(math.log(math.exp(0.8) - 1.0)))

        def get_P(self):
            l11 = torch.nn.functional.softplus(self.l11_raw) + 0.35
            l22 = torch.nn.functional.softplus(self.l22_raw) + 0.25
            return l11 * l11, l11 * self.l21, self.l21 * self.l21 + l22 * l22

        def control(self, x, v):
            z = torch.stack([x, v], dim=-1)
            return torch.clamp(self.fc2(torch.relu(self.fc1(z))).squeeze(-1), -uc_t, uc_t)

        def lyap(self, x, v):
            p11, p12, p22 = self.get_P()
            return p11 * x * x + 2.0 * p12 * x * v + p22 * v * v

        def step(self, x, v, u):
            gv0 = 2.0 * x + 3.0 * x * x + x * x * x
            vh = g_t * v - hh_t * gv0 + hh_t * u
            xn = x + h_t * vh
            gv1 = 2.0 * xn + 3.0 * xn * xn + xn * xn * xn
            vn = g_t * vh - hh_t * gv1 + hh_t * u
            return xn, vn

    model = ControllerAndLyap(width).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=8e-3)

    gx = torch.linspace(-domain_x, domain_x, 96, device=device)
    gv = torch.linspace(-domain_v, domain_v, 96, device=device)
    XX, VV = torch.meshgrid(gx, gv, indexing="ij")
    grid_x, grid_v = XX.reshape(-1), VV.reshape(-1)

    n_bnd = 256
    bx_top = torch.linspace(-domain_x, domain_x, n_bnd, device=device)
    bv_side = torch.linspace(-domain_v, domain_v, n_bnd, device=device)
    bnd_x = torch.cat([bx_top, bx_top, torch.full((n_bnd,), -domain_x, device=device), torch.full((n_bnd,), domain_x, device=device)])
    bnd_v = torch.cat([torch.full((n_bnd,), -domain_v, device=device), torch.full((n_bnd,), domain_v, device=device), bv_side, bv_side])

    cegis_pts_x = torch.empty(0, device=device)
    cegis_pts_v = torch.empty(0, device=device)
    best_spec = best_tree = None
    best_leaves = 10**9
    sat_monitor = CegisSaturationMonitor(patience=saturation_patience)

    for rnd in range(cegis_rounds):
        for _ in range(steps_per_round):
            opt.zero_grad()
            rx = (torch.rand(4096, device=device) * 2.0 - 1.0) * domain_x
            rv = (torch.rand(4096, device=device) * 2.0 - 1.0) * domain_v
            xs = torch.cat([grid_x, rx, cegis_pts_x])
            vs = torch.cat([grid_v, rv, cegis_pts_v])

            v_cur = model.lyap(xs, vs)
            u = model.control(xs, vs)
            xn, vn = model.step(xs, vs, u)
            dv = model.lyap(xn, vn) - v_cur

            in_ball = (xs.abs() <= ball_r * 0.90) & (vs.abs() <= ball_r * 0.90)
            active = (v_cur <= sublevel_c_float * 1.15) & (~in_ball)

            target_dec = torch.clamp(0.06 * v_cur, min=2.5 * eta_float)
            dec_viol = torch.relu(dv[active] + target_dec[active])
            if dec_viol.numel() > 0:
                loss_dec = 80.0 * (dec_viol ** 2).mean() + 8.0 * dec_viol.max()
                inv_viol = torch.relu(xn[active].abs() - (domain_x - 0.04)) + torch.relu(
                    vn[active].abs() - (domain_v - 0.04)
                )
                loss_inv = 40.0 * (inv_viol ** 2).mean()
            else:
                loss_dec = torch.zeros((), device=device)
                loss_inv = torch.zeros((), device=device)
            loss_bnd = 40.0 * (torch.relu((sublevel_c_float + 0.08) - model.lyap(bnd_x, bnd_v)) ** 2).mean()

            probe_x = torch.tensor([-0.52, 0.52, 0.0, 0.0, -0.40, 0.40], device=device)
            probe_v = torch.tensor([0.0, 0.0, 0.65, -0.65, 0.40, -0.40], device=device)
            loss_vol = 30.0 * (torch.relu(model.lyap(probe_x, probe_v) - (sublevel_c_float - 0.04)) ** 2).mean()

            u0 = model.control(torch.zeros(1, device=device), torch.zeros(1, device=device))
            loss_u0 = 10.0 * (u0 ** 2).mean()
            loss_reg = 0.015 * ((model.fc1.weight ** 2).mean() + (model.fc2.weight ** 2).mean() + 0.25 * (model.fc1.bias ** 2).mean())
            (loss_dec + loss_inv + loss_bnd + loss_vol + loss_u0 + loss_reg).backward()
            opt.step()

        with torch.no_grad():
            w1 = [[quantize_q4_11(float(v)) for v in row] for row in model.fc1.weight.cpu().tolist()]
            b1 = [quantize_q4_11(float(v)) for v in model.fc1.bias.cpu().tolist()]
            w2 = [quantize_q4_11(float(v)) for v in model.fc2.weight.cpu().tolist()[0]]
            b2 = quantize_q4_11(float(model.fc2.bias.cpu().tolist()[0]))
            p11_f, p12_f, p22_f = [float(t.cpu().item()) for t in model.get_P()]
            quad = QuadLyap(p11=quantize_q4_11(p11_f), p12=quantize_q4_11(p12_f), p22=quantize_q4_11(p22_f))
            ctrl = DyadicMLP(hidden=[DyadicLayer(weights=w1, bias=b1)], out_weights=w2, out_bias=b2)
            spec = LyapCertSpec(params=params, controller=ctrl, quad_lyap=quad, neural_lyap=None, domain=domain, ball=ball, sublevel_c=sublevel_c_int, eta=eta_int)

        assert check_ball_in_domain(spec)
        ok, root, failures = build_cert_tree(spec, max_leaves=max_leaves, min_width=256)
        lc = root.leaf_count()
        worst_dv = to_real(failures[0][0]) if failures else -eta_float
        worst_box_desc = None
        if failures:
            fb0 = failures[0][1]
            worst_box_desc = (
                f"x=[{to_real(fb0.x.lo):+.5f},{to_real(fb0.x.hi):+.5f}], "
                f"v=[{to_real(fb0.v.lo):+.5f},{to_real(fb0.v.hi):+.5f}], "
                f"worst_dv={worst_dv:+.6f}"
            )
        sat_dec = sat_monitor.observe(
            round_idx=rnd + 1,
            verified=ok,
            leaves=lc,
            open_boxes=len(failures),
            worst_dv=worst_dv,
            worst_box_desc=worst_box_desc,
        )
        print(
            f"[round {rnd+1}/{cegis_rounds}] verified={ok} leaves={lc} depth={root.depth()} "
            f"open={len(failures)} worst_dv={worst_dv:+.6f} sat={sat_dec.status}",
            flush=True,
        )
        if streamer is not None:
            streamer.emit({
                "room": "control",
                "badge": "UNVERIFIED / CANDIDATE",
                "round": rnd + 1,
                "width": width,
                "verified_bab": ok,
                "leaves": lc,
                "open_boxes": len(failures),
                "worst_dv": round(worst_dv, 6),
                "saturation_status": sat_dec.status,
                "sha256": spec_sha256(spec),
            })
        if ok:
            assert verify_tree_exact(spec, spec.domain, root)
            if lc < best_leaves:
                best_leaves, best_spec, best_tree = lc, spec, root
            if lc <= 800:
                break
        if sat_dec.saturated:
            print(f"[cegis] Early saturation stop: {sat_dec.reason}", flush=True)
            break
        new_x, new_v = [], []
        for _, fb in failures[:256]:
            for px, pv in [
                (to_real(fb.x.center()), to_real(fb.v.center())),
                (to_real(fb.x.lo), to_real(fb.v.lo)),
                (to_real(fb.x.lo), to_real(fb.v.hi)),
                (to_real(fb.x.hi), to_real(fb.v.lo)),
                (to_real(fb.x.hi), to_real(fb.v.hi)),
            ]:
                new_x.append(px)
                new_v.append(pv)
        if new_x:
            cegis_pts_x = torch.cat([cegis_pts_x[-4096:], torch.tensor(new_x, device=device)])
            cegis_pts_v = torch.cat([cegis_pts_v[-4096:], torch.tensor(new_v, device=device)])
        for pg in opt.param_groups:
            pg["lr"] = max(1e-3, pg["lr"] * 0.78)

    if saturation_out is not None:
        saturation_out.clear()
        saturation_out.update(sat_monitor.last_decision.to_dict())
    return best_spec, best_tree


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthesize a Q4.11 Duffing ZOH neural Lyapunov certificate.")
    ap.add_argument("--out", default="duffing_cert.json", help="Output certificate JSON path")
    ap.add_argument("--width", type=int, default=8, help="Hidden layer ReLU width")
    ap.add_argument("--seed", type=int, default=13, help="RNG seed")
    ap.add_argument("--max-leaves", type=int, default=4096, help="Maximum BaB cell budget")
    ap.add_argument("--saturation-patience", type=int, default=3, help="Consecutive stagnant rounds before early saturation halt")
    ap.add_argument("--stream-url", default=None, help="Optional opt-in <=0.2 Hz room=control URL")
    args = ap.parse_args()

    streamer = ThrottledControlStreamer(args.stream_url, os.environ.get("PHYSPROOF_STREAM_TOKEN"))
    sat_report: dict = {}
    spec, tree = train_and_verify_cegis(
        width=args.width,
        seed=args.seed,
        max_leaves=args.max_leaves,
        saturation_patience=args.saturation_patience,
        saturation_out=sat_report,
        streamer=streamer,
    )
    if spec is None or tree is None:
        print(
            f"[cegis] Failed to synthesize a verified certificate ({sat_report.get('reason', 'leaf budget exhausted')}).",
            file=sys.stderr,
        )
        sys.exit(2)

    tight = tighten_eta_and_audit(spec, tree)
    if not tight["bias_1lsb_minus_rejected"]:
        print("[cegis] 1-LSB (-1/2048) bias tamper negative control failed to reject!", file=sys.stderr)
        sys.exit(2)
    ball_trap_ok = check_ball_trap(spec, 16384)
    if not ball_trap_ok:
        print("[cegis] check_ball_trap(c_trap=16384) failed on synthesized certificate!", file=sys.stderr)
        sys.exit(2)
    passive = test_passive_baseline_fails(spec)
    if passive["passive_verified"]:
        print("[cegis] Passive u=0 negative control unexpectedly passed!", file=sys.stderr)
        sys.exit(2)
    relu_stats = check_nonlinear_relu_activity(spec)
    digest = spec_sha256(spec)
    summary = {
        "width": args.width,
        "seed": args.seed,
        "leaves": tree.leaf_count(),
        "depth": tree.depth(),
        "counts": tree.counts_by_kind(),
        "sha256": digest,
        "c_trap_q20": 16384,
        "ball_trap_ok": ball_trap_ok,
        **tight,
        "passive_baseline": passive,
        "relu_activity": relu_stats,
        "saturation_state": sat_report,
        "first_unjustified_step": (
            "Off-kernel Python Q4.11 BaB synthesis certificate; requires Lean v4.37.0 checkCertTree + "
            "nanoda_lib Wasm replay before trust."
        ),
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"summary": summary, "spec": asdict(spec), "tree": tree_to_dict(tree)}, indent=2), encoding="utf-8")
    print(f"[cegis] Wrote {out_p} (leaves={summary['leaves']}, sha256={digest[:16]}...)")


if __name__ == "__main__":
    main()
