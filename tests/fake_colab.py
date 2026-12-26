"""A fake Colab for tests: machines that keep "billing" until something really stops them.

It stands in for `subprocess.run`, answers like the `colab` and `bitflux-colab` clients, and never
starts a process. The parts that matter for money behave like google-colab-cli 0.8.1: a client that
is killed during `new` can leave a machine without a name, which `stop -s NAME` does not find.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
import inspect
import itertools
import json
import subprocess
import sys
import time
from typing import Any
from unittest import mock

REAL_RUN = subprocess.run
CLIENTS = ("colab", "bitflux-colab")
SLOT_KEYS = {"u1": "primary", "u2": "secondary", "u3": "tertiary"}


class FakeColab:
    def __init__(self) -> None:
        self.named: dict[str, dict[str, str]] = {s: {} for s in SLOT_KEYS}
        self.unnamed: dict[str, set[str]] = {s: set() for s in SLOT_KEYS}
        self.balances: dict[str, float | None] = {"u1": 4990.0, "u2": 2490.0, "u3": 2490.0}
        self.calls: list[tuple[str, list[str]]] = []
        # Seconds the server takes for `new`, and machine types it has none of.
        self.create_s: Callable[[str, list[str]], float] = lambda slot, args: 5.0
        self.unavailable: Callable[[str, list[str]], bool] = lambda slot, args: False
        # "ok", "fail" or "hang".
        self.stop_mode = "ok"
        self.listing_mode = "ok"
        self.on_exec: Callable[[str, list[str], str], tuple[int, str]] = lambda slot, args, stdin: (0, "")
        self.on_transfer: Callable[[str, list[str]], tuple[int, str]] = lambda slot, args: (0, "")
        # Commands that are not Colab clients, such as `op` or `gcloud`.
        self.on_other: Callable[..., Any] | None = None
        self._ids = itertools.count(1)

    def running(self) -> list[str]:
        """Everything that still costs money, as slot:name or slot:?endpoint."""
        return sorted(
            [f"{s}:{n}" for s, m in self.named.items() for n in m]
            + [f"{s}:?{e}" for s, m in self.unnamed.items() for e in m]
        )

    def started(self) -> list[tuple[str, list[str]]]:
        return [(s, a) for s, a in self.calls if a[0] in ("new", "start")]

    def commands(self, name: str) -> list[tuple[str, list[str]]]:
        return [(s, a) for s, a in self.calls if a[0] == name]

    def run(self, cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        words = [str(c) for c in cmd]
        client = words[0].rsplit("/", 1)[-1]
        if client not in CLIENTS:
            if self.on_other is None:
                raise AssertionError(f"test would run a real command: {words[:4]}")
            return self.on_other(words, **kwargs)
        args = words[1:]
        slot = "u1"
        if args[:1] == ["--slot"]:
            slot, args = args[1], args[2:]
        args = [a for a in args if a not in ("--no-stream", "--")]
        self.calls.append((slot, args))
        rc, out = self._answer(slot, args, cmd, kwargs)
        done = subprocess.CompletedProcess(cmd, rc, stdout=out, stderr="" if rc == 0 else out)
        if kwargs.get("check") and rc != 0:
            raise subprocess.CalledProcessError(rc, cmd, out, out)
        return done

    def _answer(self, slot: str, args: list[str], cmd: Any, kwargs: dict[str, Any]) -> tuple[int, str]:
        verb = args[0]
        timeout = kwargs.get("timeout")
        name = args[args.index("-s") + 1] if "-s" in args else ""
        if verb in ("new", "start"):
            if self.unavailable(slot, args):
                return 1, "HTTP 503 Service Unavailable"
            endpoint = f"m-s-{next(self._ids)}"
            if timeout is not None and self.create_s(slot, args) > timeout:
                self.unnamed[slot].add(endpoint)
                raise subprocess.TimeoutExpired(cmd, timeout)
            self.named[slot][name] = endpoint
            return 0, f"[colab] Session {name} ready: {endpoint}"
        if verb == "stop":
            if self.stop_mode == "hang":
                if timeout is None:
                    raise AssertionError("`stop` without a time limit would hang for ever")
                raise subprocess.TimeoutExpired(cmd, timeout)
            if self.stop_mode == "fail":
                return 1, "HTTP 503 Service Unavailable"
            if name in self.unnamed[slot]:
                self.unnamed[slot].remove(name)
                return 0, "stopped"
            if self.named[slot].pop(name, None) is None:
                return 1, f"Session {name} not found"
            return 0, "stopped"
        if verb == "sessions":
            if self.listing_mode == "hang":
                raise subprocess.TimeoutExpired(cmd, timeout or 0)
            if self.listing_mode == "fail":
                return 1, "HTTP 503 Service Unavailable"
            lines = [f"[{n}] {e} | Hardware: CPU | Shape: High-RAM" for n, e in self.named[slot].items()]
            lines += [f"[?] {e} | Hardware: CPU | Shape: Standard" for e in sorted(self.unnamed[slot])]
            return 0, "\n".join(lines) or "[colab] No active sessions found on server."
        if verb == "usage":
            balance = self.balances[slot]
            if balance is None:
                return 1, "HTTP 503 Service Unavailable"
            return 0, f"Current balance: {balance} compute units\nUsage rate: 0.0/hr\n"
        if verb == "status" and "--json" in args:
            if any(b is None for b in self.balances.values()):
                return 1, ""
            by_slot = {
                key: {
                    "authenticated": True,
                    "balance_cu": self.balances[s],
                    "active_sessions": [{"name": n} for n in self.named[s]],
                    "active_sessions_count": len(self.named[s]) + len(self.unnamed[s]),
                }
                for s, key in SLOT_KEYS.items()
            }
            return 0, json.dumps({"colab": {"by_slot": by_slot}})
        if verb == "exec":
            if name not in self.named[slot]:
                return 1, f"Session {name} not found"
            return self.on_exec(slot, args, kwargs.get("input") or "")
        if verb in ("upload", "download"):
            return self.on_transfer(slot, args)
        raise AssertionError(f"fake Colab does not know {args}")

    @contextlib.contextmanager
    def installed(self) -> Iterator[FakeColab]:
        """Replace `subprocess.run`, also where a module bound it as a default argument."""
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(subprocess, "run", self.run))
            stack.enter_context(mock.patch.object(time, "sleep", lambda s: None))
            stack.enter_context(mock.patch("shutil.which", lambda name, *a, **k: f"/usr/bin/{name}"))
            for fn in _repo_functions():
                if fn.__defaults__ and REAL_RUN in fn.__defaults__:
                    new = tuple(self.run if d is REAL_RUN else d for d in fn.__defaults__)
                    stack.enter_context(mock.patch.object(fn, "__defaults__", new))
                kw = fn.__kwdefaults__ or {}
                if any(d is REAL_RUN for d in kw.values()):
                    new_kw = {k: self.run if d is REAL_RUN else d for k, d in kw.items()}
                    stack.enter_context(mock.patch.object(fn, "__kwdefaults__", new_kw))
            yield self


def _repo_functions() -> Iterator[Any]:
    modules = [m for n, m in sys.modules.items() if n.split(".")[0] in ("campaigns", "forge", "tools")]
    for module in modules:
        for obj in list(vars(module).values()):
            members = [obj, *vars(obj).values()] if inspect.isclass(obj) else [obj]
            yield from (m for m in members if inspect.isfunction(m))
