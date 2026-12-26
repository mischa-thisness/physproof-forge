"""Start and stop one paid Colab machine without losing track of it.

Two facts about the `colab` client (google-colab-cli 0.8.1) shape this module:

- `new` stores the session name only after the server has answered. If the client is killed before
  that, a machine that the server still creates has no name: `stop -s <name>` answers "not found",
  and `sessions` lists the machine as `[?] <endpoint>`.
- After a slow answer the client itself asks again and adopts the machine it already got.

So `new` gets enough time to finish by itself, and a machine counts as stopped only when the stop
command succeeded or a listing that worked no longer shows it. A new machine without a name is
reported, not stopped: the account is shared, and somebody else may have started it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
import os
import re
import signal
import subprocess
import sys
import time
from typing import Any, TypeVar

_Row = TypeVar("_Row")

# The client waits up to 120 s for an answer and, with one retry, asks twice.
NEW_SESSION_TIMEOUT_S = 330
STOP_TIMEOUT_S = 90
LIST_TIMEOUT_S = 45
STOP_ATTEMPTS = 2

_LISTING_LINE_RE = re.compile(r"^\s*\[([^\]]+)\]\s+([A-Za-z0-9_.-]+)\s*(?:\||$)")


class MachineMayBeRunningError(RuntimeError):
    """A paid machine may still be running and this program could not stop it."""


class NotSafeToStartError(RuntimeError):
    """What runs now is unknown, or the session already runs. Nothing was started."""


@dataclass(frozen=True)
class SlotListing:
    """Machines on one account: `name -> endpoint`, and endpoints this computer has no name for."""

    endpoints: dict[str, str] = field(default_factory=dict)
    unnamed: frozenset[str] = frozenset()


@dataclass(frozen=True)
class StopOutcome:
    confirmed: bool
    detail: str = ""


def parse_sessions_listing(stdout: str) -> SlotListing | None:
    """Parse `sessions` output. None means that it does not look like a listing at all."""
    endpoints: dict[str, str] = {}
    unnamed: set[str] = set()
    for line in stdout.splitlines():
        m = _LISTING_LINE_RE.match(line)
        if not m or m.group(1).strip().lower() == "colab":
            continue
        name, endpoint = m.group(1).strip().lower(), m.group(2).strip().lower()
        if name == "?":
            unnamed.add(endpoint)
        else:
            endpoints[name] = endpoint
    if not endpoints and not unnamed and "no active sessions" not in stdout.lower():
        return None
    return SlotListing(endpoints=endpoints, unnamed=frozenset(unnamed))


def exit_on_sigterm() -> None:
    """Turn SIGTERM into SystemExit, so that `finally:` blocks still stop the machine."""
    signal.signal(signal.SIGTERM, lambda signum, _frame: sys.exit(128 + signum))


def merge_ledger_rows(known: Sequence[_Row], on_disk: Iterable[_Row]) -> list[_Row]:
    """Add rows that another process wrote to a shared ledger since it was read."""
    return [*known, *(Counter(on_disk) - Counter(known)).elements()]


def render_vm_watchdog(ttl_s: int) -> str:
    """Python source that makes the machine give itself back after `ttl_s` seconds.

    It runs inside the machine, detached from the kernel, so it also works when the computer that
    started the machine is gone. Ending the worker alone would leave the machine billing.
    """
    command = (
        f"sleep {int(ttl_s)}; kill -9 $WORKER_PID; "
        "python3 -c 'from google.colab import runtime; runtime.unassign()'; "
        "sleep 5; kill -TERM 1; sleep 5; kill -KILL 1"
    )
    return f"""import os
import subprocess

subprocess.Popen(
    ["sh", "-c", {command!r}],
    env={{**os.environ, "WORKER_PID": str(os.getpid())}},
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
"""


class PaidSession:
    """One named session on one account slot, from the first `new` to a confirmed stop."""

    def __init__(
        self,
        *,
        slot: str,
        name: str,
        base_cmd: Sequence[str] | None = None,
        runner: Callable[..., Any] | None = None,
    ) -> None:
        self.slot = slot
        self.name = name
        self.base_cmd = list(base_cmd or ("bitflux-colab", "--slot", slot, "--no-stream"))
        self.attempted = False
        self._start_unclear = False
        self._runner = runner
        self._baseline = SlotListing()

    def _run(self, args: Sequence[str], timeout_s: int, **kwargs: Any) -> Any:
        return (self._runner or subprocess.run)(
            [*self.base_cmd, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=timeout_s,
            **kwargs,
        )

    def listing(self) -> SlotListing | None:
        """Running machines, or None if the listing failed. None never means "nothing runs"."""
        try:
            proc = self._run(["sessions"], LIST_TIMEOUT_S)
        except (subprocess.TimeoutExpired, OSError):
            return None
        if proc.returncode != 0:
            return None
        return parse_sessions_listing((proc.stdout or "") + "\n" + (proc.stderr or ""))

    def check_before_start(self) -> SlotListing:
        """Remember what runs before the start. Raises if that is unknown or includes this name."""
        found = self.listing()
        if found is None:
            raise NotSafeToStartError(
                f"Cannot list the machines on {self.slot.upper()}; not starting {self.name}."
            )
        if self.name.lower() in found.endpoints:
            raise NotSafeToStartError(
                f"{self.name} already runs on {self.slot.upper()}. If it is a leftover, stop it "
                f"with: bitflux-colab --slot {self.slot} stop -s {self.name}"
            )
        self._baseline = found
        return found

    def adopt(self, *, start_unclear: bool = False) -> None:
        """Take over a session that another program starts. From here on `stop()` has to be called.

        `start_unclear` is for a program that may be killed while it starts the machine.
        """
        self._baseline = self.listing() or SlotListing()
        self.attempted = True
        self._start_unclear = start_unclear

    def new(self, flags: Sequence[str], *, timeout_s: int = NEW_SESSION_TIMEOUT_S) -> Any:
        """Run `new`. From here on `stop()` has to be called, whatever happens."""
        self.attempted = True
        clean = False
        env = dict(os.environ)
        # One retry: quick to move on when a machine type is unavailable, and still able to adopt
        # a machine whose creation was answered late.
        env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "1")
        try:
            proc = self._run(["new", "-s", self.name, *flags], timeout_s, env=env)
            clean = proc.returncode == 0
            return proc
        finally:
            self._start_unclear = self._start_unclear or not clean

    def _unexplained(self, found: SlotListing) -> list[str]:
        known = self._baseline.unnamed | set(self._baseline.endpoints.values())
        return sorted(found.unnamed - known)

    def stop(self) -> StopOutcome:
        """Stop the machine and say whether that is certain. Never raises."""
        if not self.attempted:
            return StopOutcome(True, "nothing to stop")
        detail = ""
        for _ in range(STOP_ATTEMPTS):
            try:
                proc = self._run(["stop", "-s", self.name], STOP_TIMEOUT_S)
                stopped = proc.returncode == 0
                detail = f"stop rc={proc.returncode}"
            except (subprocess.TimeoutExpired, OSError) as exc:
                stopped = False
                detail = f"stop {type(exc).__name__}"
            if stopped and not self._start_unclear:
                self.attempted = False
                return StopOutcome(True, detail)
            found = self.listing()
            if found is None:
                detail += ", listing failed"
                continue
            if self.name.lower() in found.endpoints:
                detail += ", still listed"
                continue
            strangers = self._unexplained(found)
            if strangers:
                return StopOutcome(
                    False,
                    f"{detail}, new machine without a name: {', '.join(strangers)}. If nobody else "
                    f"started it, stop it with: bitflux-colab --slot {self.slot} stop -s <endpoint>",
                )
            self.attempted = self._start_unclear = False
            return StopOutcome(True, f"{detail}, no longer listed")
        return StopOutcome(False, detail)

    def stop_or_raise(self) -> None:
        """Stop the machine; raise `MachineMayBeRunningError` unless that is certain."""
        outcome = self.stop()
        if not outcome.confirmed:
            raise MachineMayBeRunningError(self.warning(outcome))

    def warning(self, outcome: StopOutcome) -> str:
        return (
            f"MACHINE MAY STILL BE RUNNING (and billing): {self.name} on {self.slot.upper()} "
            f"({outcome.detail}). Check `bitflux-colab --slot {self.slot} sessions`."
        )


def delete_gce_vm(delete_cmd: Sequence[str]) -> StopOutcome:
    """Run a `gcloud compute instances delete` command until it is certain. Never raises."""
    absent = 0
    detail = ""
    for attempt in range(3):
        if attempt:
            time.sleep(15)
        try:
            proc = subprocess.run(
                list(delete_cmd),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            detail = f"delete {type(exc).__name__}"
            continue
        error = (proc.stderr or "").strip()
        detail = f"delete rc={proc.returncode} {error[-300:]}".strip()
        absent += "not found" in error.lower()
        # Right after an interrupted `create`, one "not found" can come too early.
        if proc.returncode == 0 or absent == 2:
            return StopOutcome(True, detail)
    return StopOutcome(False, detail)


def stop_all_or_raise(sessions: Iterable[PaidSession]) -> None:
    """Stop every machine, then raise if that is not certain for one of them."""
    warnings = [s.warning(o) for s, o in [(s, s.stop()) for s in sessions] if not o.confirmed]
    if warnings:
        print("\n".join(warnings), file=sys.stderr, flush=True)
        raise MachineMayBeRunningError("\n".join(warnings))
