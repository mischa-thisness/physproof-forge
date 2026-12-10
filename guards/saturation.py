#!/usr/bin/env python3
"""Pure-stdlib Information-Saturation Early Stoppers for physproof-forge (Wave 1A & Wave 2).

Implements bounded search saturation rules alongside hard wall-clock/CU kill-switches:
  - Wave 2 empirical physics sweeps: halts early when consecutive episodes fail to
    improve look-elsewhere trial-adjusted `log B_10` and clean-room MDL (or hit the
    global trial budget / repeat the same irreducible `first_unjustified_step`),
    preventing look-elsewhere p-hacking and preserving `ProspectivePreCommitted` power.
  - Wave 1A CEGIS / BaB loops: halts early when consecutive unverified rounds fail to
    shrink worst Lyapunov violation `worst_dv` and open box count, or when verified
    refinement rounds stop shrinking certified leaf count, returning the exact worst
    counterexample box as `first_unjustified_step` for human handover.

Zero third-party dependencies (Python >= 3.10 standard library only).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Sequence

ALLOWED_SATURATION_STATUSES: tuple[str, ...] = (
    "active",
    "converged",
    "saturated_information_plateau",
    "saturated_trial_budget",
    "saturated_compute_cap",
    "saturated_irreducible_gap",
)


@dataclass(frozen=True)
class SaturationDecision:
    status: str
    saturated: bool
    reason: str
    should_handoff_to_human: bool
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_wave2_saturation(
    entries: Sequence[dict[str, Any]],
    *,
    patience: int = 3,
    min_log_b10_gain_nats: float = 0.25,
    min_mdl_gain_nats: float = 0.25,
    max_cumulative_trials: int = 32,
    max_consecutive_same_obstruction: int = 3,
) -> SaturationDecision:
    """Evaluate information saturation across a Wave 2 trial-ledger history.

    Each entry may include:
      - `log_b10_trial_adjusted` (or `log_b10_1x`)
      - `delta_mdl_bsm_minus_sm` (lower is better for BSM vs SM null)
      - `first_unjustified_step` (string describing weakest off-kernel assumption)
      - `prior_sign_flip` (optional bool)
      - `batch_id` (optional string grouping a simultaneous order-invariant template sweep)
    """
    n_trials = len(entries)
    if n_trials == 0:
        return SaturationDecision(
            status="active",
            saturated=False,
            reason="No trials recorded yet; search loop active.",
            should_handoff_to_human=False,
            metrics={"cumulative_trials": 0, "evaluation_rounds": 0, "consecutive_no_gain": 0},
        )

    # Collapse contiguous or matching `batch_id` groups into order-invariant batch rounds,
    # while preserving unbatched sequential entries 1-for-1. Apply a uniform global
    # look-elsewhere penalty `ln(n_trials)` whenever raw `log_b10_1x` is recorded so early
    # trials do not enjoy an artificially lower penalty than later trials.
    global_le_penalty = math.log(max(1, n_trials))

    def _effective_b10(e: dict[str, Any]) -> float:
        if "log_b10_1x" in e and e["log_b10_1x"] is not None:
            return float(e["log_b10_1x"]) - global_le_penalty
        return float(e.get("log_b10_trial_adjusted", 0.0))

    rounds: list[dict[str, Any]] = []
    batch_index_by_id: dict[str, int] = {}
    for entry in entries:
        bid_raw = entry.get("batch_id")
        bid = str(bid_raw).strip() if bid_raw is not None else ""
        cur_b10 = _effective_b10(entry)
        cur_mdl_raw = entry.get("delta_mdl_bsm_minus_sm")
        cur_mdl = float(cur_mdl_raw) if cur_mdl_raw is not None else None
        obs_str = str(entry.get("first_unjustified_step", "")).strip()
        if bid:
            if bid not in batch_index_by_id:
                batch_index_by_id[bid] = len(rounds)
                rounds.append(
                    {
                        "b10": cur_b10,
                        "mdl": cur_mdl,
                        "obstruction": obs_str,
                    }
                )
            else:
                r = rounds[batch_index_by_id[bid]]
                if cur_b10 > r["b10"]:
                    r["b10"] = cur_b10
                    if obs_str:
                        r["obstruction"] = obs_str
                if cur_mdl is not None and (r["mdl"] is None or cur_mdl < r["mdl"]):
                    r["mdl"] = cur_mdl
        else:
            rounds.append({"b10": cur_b10, "mdl": cur_mdl, "obstruction": obs_str})

    best_log_b10: float | None = None
    best_delta_mdl: float | None = None
    consecutive_no_gain = 0
    consecutive_same_obstruction = 0
    last_obstruction = ""

    for rnd in rounds:
        cur_b10 = float(rnd["b10"])
        cur_mdl = rnd["mdl"]

        improved = False
        if best_log_b10 is None:
            best_log_b10 = cur_b10
            improved = True
        elif cur_b10 >= best_log_b10 + min_log_b10_gain_nats:
            best_log_b10 = cur_b10
            improved = True

        if cur_mdl is not None:
            if best_delta_mdl is None:
                best_delta_mdl = cur_mdl
                improved = True
            elif cur_mdl <= best_delta_mdl - min_mdl_gain_nats:
                best_delta_mdl = cur_mdl
                improved = True

        if improved:
            consecutive_no_gain = 0
        else:
            consecutive_no_gain += 1

        obstruction = str(rnd["obstruction"]).strip()
        if obstruction:
            if obstruction == last_obstruction:
                consecutive_same_obstruction += 1
            else:
                last_obstruction = obstruction
                consecutive_same_obstruction = 1
        else:
            last_obstruction = ""
            consecutive_same_obstruction = 0

    n_rounds = len(rounds)
    metrics: dict[str, Any] = {
        "cumulative_trials": n_trials,
        "evaluation_rounds": n_rounds,
        "max_cumulative_trials": max_cumulative_trials,
        "patience": patience,
        "consecutive_no_gain": consecutive_no_gain,
        "consecutive_same_obstruction": consecutive_same_obstruction,
        "best_trial_adjusted_log_b10": round(best_log_b10, 5) if best_log_b10 is not None else None,
        "best_delta_mdl_bsm_minus_sm": round(best_delta_mdl, 5) if best_delta_mdl is not None else None,
    }

    if n_trials >= max_cumulative_trials:
        return SaturationDecision(
            status="saturated_trial_budget",
            saturated=True,
            reason=(
                f"Reached global trial budget ({n_trials}/{max_cumulative_trials}); "
                "halting search to protect look-elsewhere power and ProspectivePreCommitted validity."
            ),
            should_handoff_to_human=True,
            metrics=metrics,
        )

    if n_rounds > 1 and consecutive_no_gain >= patience:
        return SaturationDecision(
            status="saturated_information_plateau",
            saturated=True,
            reason=(
                f"Information plateau: {consecutive_no_gain} consecutive rounds failed to improve "
                f"trial-adjusted log B_10 by >= {min_log_b10_gain_nats} nats or delta MDL by >= "
                f"{min_mdl_gain_nats} nats; halting and handing off Verdict Card."
            ),
            should_handoff_to_human=True,
            metrics=metrics,
        )

    if (
        last_obstruction
        and n_rounds >= max_consecutive_same_obstruction
        and consecutive_same_obstruction >= max_consecutive_same_obstruction
        and consecutive_no_gain >= max(1, max_consecutive_same_obstruction - 1)
    ):
        return SaturationDecision(
            status="saturated_irreducible_gap",
            saturated=True,
            reason=(
                f"Irreducible off-kernel ceiling repeated across {consecutive_same_obstruction} "
                f"consecutive episodes without gain: {last_obstruction}"
            ),
            should_handoff_to_human=True,
            metrics=metrics,
        )

    return SaturationDecision(
        status="active",
        saturated=False,
        reason=(
            f"Active ({n_trials}/{max_cumulative_trials} trials across {n_rounds} round(s), "
            f"consecutive_no_gain={consecutive_no_gain}/{patience}); within information budget."
        ),
        should_handoff_to_human=False,
        metrics=metrics,
    )


class CegisSaturationMonitor:
    """Information-saturation early stopper for Wave 1A CEGIS / CROWN BaB loops."""

    def __init__(
        self,
        *,
        patience: int = 3,
        min_dv_improvement: float = 1e-5,
        min_open_box_drop_frac: float = 0.05,
        min_leaf_drop_frac: float = 0.05,
    ) -> None:
        if patience < 1:
            raise ValueError("patience must be >= 1")
        self.patience = patience
        self.min_dv_improvement = float(min_dv_improvement)
        self.min_open_box_drop_frac = float(min_open_box_drop_frac)
        self.min_leaf_drop_frac = float(min_leaf_drop_frac)

        self.rounds_observed = 0
        self.best_worst_dv: float | None = None
        self.best_open_boxes: int | None = None
        self.best_verified_leaves: int | None = None
        self.stagnant_unverified_rounds = 0
        self.stagnant_verified_rounds = 0
        self.last_worst_box: str | None = None
        self.last_decision = SaturationDecision(
            status="active",
            saturated=False,
            reason="CEGIS loop initialized.",
            should_handoff_to_human=False,
            metrics={},
        )

    def observe(
        self,
        *,
        round_idx: int,
        verified: bool,
        leaves: int,
        open_boxes: int,
        worst_dv: float,
        worst_box_desc: str | None = None,
    ) -> SaturationDecision:
        """Record one CEGIS round and return whether the search loop has saturated."""
        self.rounds_observed += 1
        if worst_box_desc:
            self.last_worst_box = worst_box_desc

        if verified:
            self.stagnant_unverified_rounds = 0
            if self.best_verified_leaves is None:
                self.best_verified_leaves = leaves
                self.stagnant_verified_rounds = 0
            else:
                target_leaves = self.best_verified_leaves * (1.0 - self.min_leaf_drop_frac)
                if leaves <= target_leaves and leaves < self.best_verified_leaves:
                    self.best_verified_leaves = leaves
                    self.stagnant_verified_rounds = 0
                else:
                    self.stagnant_verified_rounds += 1
                    if leaves < self.best_verified_leaves:
                        self.best_verified_leaves = leaves

            metrics = {
                "round": round_idx,
                "best_verified_leaves": self.best_verified_leaves,
                "stagnant_verified_rounds": self.stagnant_verified_rounds,
                "patience": self.patience,
            }
            if self.stagnant_verified_rounds >= self.patience:
                self.last_decision = SaturationDecision(
                    status="converged",
                    saturated=True,
                    reason=(
                        f"Verified certificate leaf count plateaued at {self.best_verified_leaves} "
                        f"for {self.stagnant_verified_rounds} consecutive rounds; stopping early."
                    ),
                    should_handoff_to_human=False,
                    metrics=metrics,
                )
            else:
                self.last_decision = SaturationDecision(
                    status="active",
                    saturated=False,
                    reason=f"Verified certificate active at {leaves} leaves (best={self.best_verified_leaves}).",
                    should_handoff_to_human=False,
                    metrics=metrics,
                )
            return self.last_decision

        # Unverified round: track strict improvement in worst_dv or open_boxes
        improved = False
        if self.best_worst_dv is None:
            self.best_worst_dv = worst_dv
            improved = True
        elif worst_dv <= self.best_worst_dv - self.min_dv_improvement:
            self.best_worst_dv = worst_dv
            improved = True

        if self.best_open_boxes is None:
            self.best_open_boxes = open_boxes
            improved = True
        elif open_boxes <= self.best_open_boxes * (1.0 - self.min_open_box_drop_frac) and open_boxes < self.best_open_boxes:
            self.best_open_boxes = open_boxes
            improved = True
        elif open_boxes < self.best_open_boxes:
            self.best_open_boxes = open_boxes

        if improved:
            self.stagnant_unverified_rounds = 0
        else:
            self.stagnant_unverified_rounds += 1

        metrics = {
            "round": round_idx,
            "leaves": leaves,
            "open_boxes": open_boxes,
            "worst_dv": round(worst_dv, 6),
            "best_worst_dv": round(self.best_worst_dv, 6),
            "best_open_boxes": self.best_open_boxes,
            "stagnant_unverified_rounds": self.stagnant_unverified_rounds,
            "patience": self.patience,
            "first_unjustified_step": self.last_worst_box or "no violating box recorded",
        }
        if self.rounds_observed > 1 and self.stagnant_unverified_rounds >= self.patience:
            box_note = f" Worst counterexample box: {self.last_worst_box}." if self.last_worst_box else ""
            self.last_decision = SaturationDecision(
                status="saturated_information_plateau",
                saturated=True,
                reason=(
                    f"CEGIS plateaued across {self.stagnant_unverified_rounds} consecutive unverified rounds "
                    f"(best worst_dv={self.best_worst_dv:+.6f}, open_boxes={open_boxes}); "
                    f"halting before leaf-budget burn.{box_note}"
                ),
                should_handoff_to_human=True,
                metrics=metrics,
            )
        else:
            self.last_decision = SaturationDecision(
                status="active",
                saturated=False,
                reason=(
                    f"CEGIS round {round_idx} active "
                    f"(stagnant={self.stagnant_unverified_rounds}/{self.patience}, worst_dv={worst_dv:+.6f})."
                ),
                should_handoff_to_human=False,
                metrics=metrics,
            )
        return self.last_decision
