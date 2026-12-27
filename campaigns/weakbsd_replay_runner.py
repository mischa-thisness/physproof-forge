#!/usr/bin/env python3
"""CNL-20261220-BEA0 Wave 2 — Detached 0-LLM-Token WeakBSD Kernel Replay Runner.

Pure Python >= 3.10 standard library (zero third-party dependencies, `kernel_authority == 0`,
zero PII / emails / surnames / hardcoded bucket names / local paths / hostnames / tokens).

Implements the ratified `CNL-20261220-BEA0` §5-§6 security, hardware, and kill-switch contract
for independent kernel replay of `openai/math @ 25d68c071b4859f800ddbe07a3d51f37830104d2`
(`OAI.NumberTheory.BSD.WeakBSD` + `ComparatorChallenges.BSD`, stock Lean `v4.34.1` + unpatched
`Mathlib @ d13f23b723b8`) on Colab `U1` `TPU v5e-1`:

  1. Zero-Rebuild `LD_PRELOAD` `.olean` `MMAP=OFF` Shim:
       - Services Lean `.olean`/`.ilean`/`.ir`/`.sig` `mmap()`/`mmap64()` calls via
         `posix_memalign` + `pread64` on the `brk()` heap, paired with
         `GLIBC_TUNABLES=glibc.malloc.mmap_max=0:glibc.malloc.arena_max=1`, keeping Lean
         per-process VMAs far below Linux's `vm.max_map_count = 65530` limit (`< 500` VMAs).
       - Caps `sysconf(_SC_NPROCESSORS_ONLN/_CONF)`, `get_nprocs()`, and `get_nprocs_conf()`
         to `WEAKBSD_MAX_PROCS` (`-j 16` on `24` vCPU / `47.05 GiB` `TPU v5e-1`).
  2. Strict Scoped `radcomOptions` Verification:
       - Audits `lakefile.lean` so `radcomOptions` (`precompileModules := true` / Lean 4.32
         transparency flags) remains strictly scoped to `OAI.NumberTheory.BSD.RADCOM` and
         `RADCOM.Chase` (never enabled globally on `OAI` or `package`).
  3. Zero VM Secret Exposure (Pre-Mortem `P1`):
       - Fail-closed payload scanner blocks Cloudflare tokens (`LIVE_INGEST_TOKEN`,
         `ENGINE_INGEST_TOKEN`), broad GCP OAuth2 tokens (`ya29.*`, `gcloud` tokens, service
         account private keys), and 1Password tokens from ever entering the Colab VM.
       - Checkpointing uses host-minted single-object short-lived GCS V4 Signed URLs strictly
         under `gs://<bucket>/weakbsd-replay/<run_id>/*` (or host-pulled `bitflux-colab
         download` + host `gcloud storage cp` fallback if V4 signing keys are absent locally),
         with SHA-256 verification on the host.
       - Coarse ~500-module progress rollups are relayed strictly from the trusted host to
         `room="engine"` via `ENGINE_INGEST_TOKEN` (fail-closed refusal for `room="lab"` or
         `room="main"`).
  4. Hard Kill Criteria (`K2`) & Sibling Session Protection:
       - Immediately triggers abort + `exp-weakbsd-*` teardown if peak RSS `> 44.0 GiB`,
         `RADCOM` `precompileModules` fails, or elapsed/projected runtime `> 10.0h` or
         `> 40.0 CU`.
       - No code measures GCP spend during a run. Instead `gce-highmem-verify` refuses to start
         if its longest possible run can cost more than `$0.50` beyond `--gcp-credit-usd`. The
         Colab commands do not check what their GCS checkpoints cost.
       - Fail-closed refusal (`SiblingSessionProtectionError`) to touch or stop pre-existing
         sibling sessions including `m-hm-ase1a0-18vxs6hp1w5sh`.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
from dataclasses import dataclass
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Iterable, Mapping, Sequence

# Ensure package-relative imports resolve when invoked directly as a script from any cwd.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from campaigns.colab_runner import SiblingSessionProtectionError  # noqa: E402
from campaigns.paid_session import (  # noqa: E402
    MachineMayBeRunningError,
    PaidSession,
    StopOutcome,
    delete_gce_vm,
    exit_on_sigterm,
)
from guards.pple_receipt import assert_zero_pii, find_pii_or_local_paths  # noqa: E402

# ---------------------------------------------------------------------------
# Ratified CNL-20261220-BEA0 Constants (Zero PII / Zero Hardcoded Secrets)
# ---------------------------------------------------------------------------
KERNEL_AUTHORITY: int = 0
SCHEMA_REPLAY_PLAN = "physproof-weakbsd-replay-plan/v1"
SCHEMA_REPLAY_RECEIPT = "physproof-weakbsd-replay-receipt/v1"
SCHEMA_CANARY_RECEIPT = "physproof-weakbsd-g2-1-canary-receipt/v1"
SCHEMA_GCE_HIGHMEM_PLAN = "physproof-weakbsd-gce-highmem-plan/v1"
SCHEMA_GCE_HIGHMEM_RECEIPT = "physproof-weakbsd-gce-highmem-receipt/v1"

OPENAI_MATH_REPO_URL = "https://github.com/openai/math.git"
OPENAI_MATH_PINNED_SHA = "25d68c071b4859f800ddbe07a3d51f37830104d2"
UNPATCHED_MATHLIB_SHA_PREFIX = "d13f23b723b8"
PINNED_LEAN_TOOLCHAIN = "leanprover/lean4:v4.34.1"
EXPECTED_WEAKBSD_TOTAL_MODULES: int = 14694
EXPECTED_WEAKBSD_FULL_OLEANS: int = 14695

# Ephemeral zero-SA GCE High-RAM (>=256 GiB) stock `leanchecker --fresh` verifier defaults
GCE_HIGHMEM_DEFAULT_MACHINE = "n2-highmem-32"
GCE_HIGHMEM_ALLOWED_MACHINES: tuple[str, ...] = (
    "n2-highmem-32",
    "n2-highmem-64",
    "n2d-highmem-32",
    "c3-highmem-44",
)
GCE_HIGHMEM_DEFAULT_ZONES: tuple[str, ...] = (
    "us-central1-a",
    "us-central1-b",
    "us-central1-c",
    "us-central1-f",
)
GCE_HIGHMEM_DEFAULT_BOOT_DISK_GB: int = 120
GCE_HIGHMEM_MIN_BOOT_DISK_GB: int = 100
GCE_HIGHMEM_MAX_BOOT_DISK_GB: int = 500
GCE_HIGHMEM_MIN_VM_MAX_MAP_COUNT: int = 262144
GCE_HIGHMEM_DEFAULT_MAX_RUN_DURATION_S: int = 12600  # 3.5h hypervisor-enforced auto-delete
GCE_HIGHMEM_HARD_MAX_RUN_DURATION_S: int = 14400     # 4.0h hard ceiling
GCE_HIGHMEM_DEFAULT_MAX_RSS_GIB: float = 235.0
GCE_HIGHMEM_DEFAULT_MAX_WALL_S: int = 11700          # 3.25h host guard inside 3.5h hypervisor DELETE
GCE_HIGHMEM_USD_PER_VCPU_HOUR: float = 2.10 / 32       # n2-highmem list price, memory included
GCE_HIGHMEM_ALLOWED_VM_PREFIX = "exp-weakbsd-"
GCE_ZONE_RE = re.compile(r"^[a-z]+-[a-z0-9]+[0-9]-[a-z]$")
GCLOUD_CONFIG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
LEAN_MODULE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.]*$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

DEFAULT_SLOT = "u1"
ALLOWED_SLOTS: tuple[str, ...] = ("u1", "u2", "u3")
DEFAULT_SESSION_NAME = "exp-weakbsd-replay-u1"
ALLOWED_SESSION_PREFIX = "exp-weakbsd-"
REQUIRED_TPU_VARIANT = "V5E1"
TPU_V5E1_CU_PER_HR: float = 3.43
TPU_V5E1_RAM_GIB: float = 47.05
DEFAULT_JOBS: int = 16
CHECKPOINT_INTERVAL_SECONDS: int = 45 * 60
PROGRESS_ROLLUP_MODULE_STRIDE: int = 500
CANARY_ROLLUP_MODULE_STRIDE: int = 100

# Gate G2-1 thresholds
G2_1_MAX_RSS_GIB: float = 40.0
G2_1_MAX_LEAN_VMAS: int = 500
G2_1_MIN_MODULES: int = 500
G2_1_TIMEBOX_MINUTES: float = 30.0

# Hard Kill Criteria (K2)
K2_MAX_RSS_GIB: float = 44.0
K2_MAX_HOURS: float = 10.0
K2_MAX_CU: float = 40.0
K2_MAX_NET_GCP_USD: float = 0.50
MAX_CONSECUTIVE_POLL_ERRORS: int = 10

# Mandatory room isolation (`CNL-20261220-BEA0` Fault Line 4)
ALLOWED_TELEMETRY_ROOM = "engine"
DEFAULT_OBSERVATORY_URL = "https://physproof.thisness.us"

# Strict canonical targets
CANARY_REQUIRED_TARGETS: tuple[str, ...] = (
    "OAI.NumberTheory.Transcendence.Shared.SpectralBooks.Wick",
    "OAI.NumberTheory.Transcendence.Shared.SpectralBooks.Fermion",
    "OAI.NumberTheory.BSD.RADCOM.Chase",
)
FULL_REPLAY_TARGETS: tuple[str, ...] = (
    "OAI.NumberTheory.BSD.WeakBSD",
    "ComparatorChallenges.BSD",
)
WEAKBSD_MAIN_THEOREM = "WeierstrassCurve.Affine.Rat.weakBSD"
EXPECTED_STANDARD_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})

# Strict sibling-session protection (includes pre-existing U1 CPU High-RAM sibling)
PROTECTED_SIBLING_SESSIONS: frozenset[str] = frozenset(
    {
        "m-hm-ase1a0-18vxs6hp1w5sh",
        "weakbsd-replay",
        "physproof",
        "physproof-main",
        "physproof-metal",
        "rung2-pi-audit",
        "pi-lab-num",
        "protopia-sim",
    }
)
PROTECTED_SIBLING_PREFIXES: tuple[str, ...] = (
    "m-hm-",
    "weakbsd-replay",
    "physproof",
    "rung2-",
    "pi-lab-",
    "pt-",
    "protopia-",
    "nb09",
    "nb10",
    "trailscan-",
    "vm-",
    "metal-",
)

SESSION_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{3,62}$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")
BUCKET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$")
CHECKPOINT_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
FORBIDDEN_PRODUCTION_BUCKET_SUBSTRINGS: tuple[str, ...] = ("physproof-cache",)

# Patterns that must NEVER appear inside any script/env transmitted to the Colab VM
VM_FORBIDDEN_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cf_live_ingest_token_ref", re.compile(r"\b(?:PHYSPROOF_)?LIVE_INGEST_TOKEN\b")),
    ("cf_engine_ingest_token_ref", re.compile(r"\b(?:PHYSPROOF_)?ENGINE_INGEST_TOKEN\b")),
    ("gcp_oauth2_access_token", re.compile(r"\bya29\.[A-Za-z0-9._-]{12,}")),
    ("gcp_adc_env_ref", re.compile(r"\bGOOGLE_APPLICATION_CREDENTIALS\b")),
    ("gcloud_token_mint", re.compile(r"\bgcloud\s+auth\s+print-(?:access|identity)-token\b")),
    ("private_key_pem", re.compile(r"-----BEGIN (?:RSA |EC |ED25519 |OPENSSH )?PRIVATE KEY-----")),
    ("sa_private_key_json", re.compile(r'"private_key"\s*:\s*"')),
    ("op_service_account_token", re.compile(r"\b(?:OP_SERVICE_ACCOUNT_TOKEN|ops_[A-Za-z0-9._-]{12,})")),
    ("bearer_header_literal", re.compile(r"Authorization[\"']?\s*:\s*[\"']Bearer\s+[A-Za-z0-9._-]{12,}")),
)

GLIBC_TUNABLES_MMAP_OFF = "glibc.malloc.mmap_max=0:glibc.malloc.arena_max=1"

_NODE_V4_SIGNER_JS = r"""
import crypto from 'node:crypto';
let input = '';
process.stdin.setEncoding('utf8');
for await (const chunk of process.stdin) input += chunk;
const req = JSON.parse(input);
const sa = JSON.parse(req.sa_json);
const now = new Date();
const isoDate = now.toISOString().replace(/[-:]/g, '').slice(0, 8);
const isoTime = now.toISOString().replace(/[-:]/g, '').slice(0, 15) + 'Z';
const credScope = `${isoDate}/auto/storage/goog4_request`;
const credential = `${sa.client_email}/${credScope}`;
const host = 'storage.googleapis.com';
const encodedObj = req.object.split('/').map(encodeURIComponent).join('/');
const canonicalUri = `/${req.bucket}/${encodedObj}`;
const headers = { host };
if (req.content_type) headers['content-type'] = req.content_type;
const headerNames = Object.keys(headers).sort();
const signedHeaders = headerNames.join(';');
const canonicalHeaders = headerNames.map(k => `${k}:${headers[k]}\n`).join('');
const qParams = [
  ['X-Goog-Algorithm', 'GOOG4-RSA-SHA256'],
  ['X-Goog-Credential', credential],
  ['X-Goog-Date', isoTime],
  ['X-Goog-Expires', String(req.expires_sec || 900)],
  ['X-Goog-SignedHeaders', signedHeaders],
].sort((a, b) => a[0].localeCompare(b[0]));
const canonicalQuery = qParams.map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`).join('&');
const canonicalRequest = [
  req.method, canonicalUri, canonicalQuery, canonicalHeaders, signedHeaders, 'UNSIGNED-PAYLOAD'
].join('\n');
const reqHash = crypto.createHash('sha256').update(canonicalRequest).digest('hex');
const stringToSign = ['GOOG4-RSA-SHA256', isoTime, credScope, reqHash].join('\n');
const signer = crypto.createSign('RSA-SHA256');
signer.update(stringToSign);
const sigHex = signer.sign(sa.private_key, 'hex');
const url = `https://${host}${canonicalUri}?${canonicalQuery}&X-Goog-Signature=${sigHex}`;
process.stdout.write(JSON.stringify({ url }));
"""


class WeakBSDReplayError(RuntimeError):
    """Base error for fail-closed WeakBSD replay runner violations."""


class VMSecretBoundaryError(WeakBSDReplayError):
    """Raised when forbidden credentials or tokens attempt to cross into a Colab VM payload."""


class RadcomScopingError(WeakBSDReplayError):
    """Raised when `radcomOptions` / `precompileModules` leaks outside `RADCOM` targets."""


# ---------------------------------------------------------------------------
# 1. LD_PRELOAD `.olean` MMAP=OFF + Worker-Cap C Source Generator
# ---------------------------------------------------------------------------
def generate_olean_nommap_shim_c(
    *,
    table_capacity: int = 262144,
    alignment: int = 4096,
    max_procs_ceiling: int = 256,
) -> str:
    """Generate thread-safe C source for the `LD_PRELOAD` `.olean` `MMAP=OFF` + worker-cap shim.

    Combined with `GLIBC_TUNABLES="glibc.malloc.mmap_max=0:glibc.malloc.arena_max=1"`, this
    replaces file-backed private `mmap()`/`mmap64()` calls on Lean `.olean`/`.ilean`/`.ir`/`.sig`
    descriptors with `posix_memalign()` + `pread64()` reads onto the `brk()` heap (`0` new VMAs),
    and caps `sysconf(_SC_NPROCESSORS_ONLN/_CONF)`, `get_nprocs()`, and `get_nprocs_conf()` to
    `WEAKBSD_MAX_PROCS`.
    """
    if table_capacity < 1024 or (table_capacity & (table_capacity - 1)) != 0:
        raise ValueError(f"table_capacity must be a power of 2 >= 1024, got {table_capacity}")
    if alignment < 64 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a power of 2 >= 64, got {alignment}")
    if not (1 <= max_procs_ceiling <= 1024):
        raise ValueError(f"max_procs_ceiling must be in [1, 1024], got {max_procs_ceiling}")

    return f"""#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysinfo.h>
#include <unistd.h>

static long weakbsd_max_procs(void) {{
    const char *s = getenv("WEAKBSD_MAX_PROCS");
    if (!s || !*s) return 0;
    long v = strtol(s, NULL, 10);
    return (v > 0 && v <= {max_procs_ceiling}) ? v : 0;
}}

long sysconf(int name) {{
    static long (*real_sysconf)(int) = NULL;
    if (!real_sysconf) real_sysconf = dlsym(RTLD_NEXT, "sysconf");
    if (name == _SC_NPROCESSORS_ONLN || name == _SC_NPROCESSORS_CONF) {{
        long cap = weakbsd_max_procs();
        if (cap > 0) return cap;
    }}
    return real_sysconf(name);
}}

int get_nprocs(void) {{
    static int (*real_get_nprocs)(void) = NULL;
    if (!real_get_nprocs) real_get_nprocs = dlsym(RTLD_NEXT, "get_nprocs");
    long cap = weakbsd_max_procs();
    return (cap > 0) ? (int)cap : real_get_nprocs();
}}

int get_nprocs_conf(void) {{
    static int (*real_get_nprocs_conf)(void) = NULL;
    if (!real_get_nprocs_conf) real_get_nprocs_conf = dlsym(RTLD_NEXT, "get_nprocs_conf");
    long cap = weakbsd_max_procs();
    return (cap > 0) ? (int)cap : real_get_nprocs_conf();
}}

#define TAB_CAP {table_capacity}
#define SHIM_ALIGN {alignment}
static void *g_ptrs[TAB_CAP];
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

static inline size_t ptr_hash(void *p) {{
    uintptr_t x = (uintptr_t)p;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (size_t)(x & (TAB_CAP - 1));
}}

static int tab_insert(void *p) {{
    pthread_mutex_lock(&g_lock);
    size_t idx = ptr_hash(p);
    for (size_t i = 0; i < TAB_CAP; i++) {{
        size_t j = (idx + i) & (TAB_CAP - 1);
        if (g_ptrs[j] == NULL || g_ptrs[j] == (void *)1) {{
            g_ptrs[j] = p;
            pthread_mutex_unlock(&g_lock);
            return 1;
        }}
    }}
    pthread_mutex_unlock(&g_lock);
    return 0;
}}

static int tab_remove(void *p) {{
    pthread_mutex_lock(&g_lock);
    size_t idx = ptr_hash(p);
    for (size_t i = 0; i < TAB_CAP; i++) {{
        size_t j = (idx + i) & (TAB_CAP - 1);
        if (g_ptrs[j] == NULL) break;
        if (g_ptrs[j] == p) {{
            g_ptrs[j] = (void *)1;
            pthread_mutex_unlock(&g_lock);
            return 1;
        }}
    }}
    pthread_mutex_unlock(&g_lock);
    return 0;
}}

static int is_lean_artifact_fd(int fd) {{
    if (fd < 0) return 0;
    char linkpath[64], target[512];
    snprintf(linkpath, sizeof(linkpath), "/proc/self/fd/%d", fd);
    ssize_t n = readlink(linkpath, target, sizeof(target) - 1);
    if (n <= 0) return 0;
    target[n] = '\\0';
    return (strstr(target, ".olean") != NULL || strstr(target, ".ilean") != NULL ||
            strstr(target, ".ir") != NULL || strstr(target, ".sig") != NULL);
}}

static void *emulate_mmap(size_t length, int fd, off64_t offset) {{
    if (length == 0) return MAP_FAILED;
    void *buf = NULL;
    if (posix_memalign(&buf, SHIM_ALIGN, length) != 0 || !buf) {{
        errno = ENOMEM;
        return MAP_FAILED;
    }}
    size_t total = 0;
    while (total < length) {{
        ssize_t n = pread64(fd, (char *)buf + total, length - total, offset + (off64_t)total);
        if (n < 0) {{
            if (errno == EINTR) continue;
            free(buf);
            return MAP_FAILED;
        }}
        if (n == 0) {{
            memset((char *)buf + total, 0, length - total);
            break;
        }}
        total += (size_t)n;
    }}
    if (!tab_insert(buf)) {{
        free(buf);
        errno = ENOMEM;
        return MAP_FAILED;
    }}
    return buf;
}}

void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {{
    static void *(*real_mmap)(void *, size_t, int, int, int, off_t) = NULL;
    if (!real_mmap) real_mmap = dlsym(RTLD_NEXT, "mmap");
    if (fd >= 0 && !(flags & MAP_FIXED) && !(flags & MAP_SHARED) && is_lean_artifact_fd(fd)) {{
        return emulate_mmap(length, fd, (off64_t)offset);
    }}
    return real_mmap(addr, length, prot, flags, fd, offset);
}}

void *mmap64(void *addr, size_t length, int prot, int flags, int fd, off64_t offset) {{
    static void *(*real_mmap64)(void *, size_t, int, int, int, off64_t) = NULL;
    if (!real_mmap64) real_mmap64 = dlsym(RTLD_NEXT, "mmap64");
    if (fd >= 0 && !(flags & MAP_FIXED) && !(flags & MAP_SHARED) && is_lean_artifact_fd(fd)) {{
        return emulate_mmap(length, fd, offset);
    }}
    return real_mmap64(addr, length, prot, flags, fd, offset);
}}

int munmap(void *addr, size_t length) {{
    static int (*real_munmap)(void *, size_t) = NULL;
    if (!real_munmap) real_munmap = dlsym(RTLD_NEXT, "munmap");
    if (addr && tab_remove(addr)) {{
        free(addr);
        return 0;
    }}
    return real_munmap(addr, length);
}}
"""


def build_shim_env_vars(
    *,
    jobs: int = DEFAULT_JOBS,
    shim_so_path: str = "/tmp/libolean_nommap.so",
) -> dict[str, str]:
    """Return environment variables activating `MMAP=OFF` + `-j <jobs>` worker capping."""
    if not (1 <= jobs <= 24):
        raise ValueError(f"jobs must be in [1, 24] for TPU v5e-1 safety, got {jobs}")
    if not shim_so_path or not shim_so_path.endswith(".so"):
        raise ValueError(f"Invalid shim_so_path: {shim_so_path!r}")
    return {
        "LD_PRELOAD": shim_so_path,
        "GLIBC_TUNABLES": GLIBC_TUNABLES_MMAP_OFF,
        "WEAKBSD_MAX_PROCS": str(jobs),
        "LEAN_NUM_THREADS": str(jobs),
    }


# ---------------------------------------------------------------------------
# 2. Scoped `radcomOptions` Lakefile Auditor (`RADCOM` & `RADCOM.Chase` ONLY)
# ---------------------------------------------------------------------------
_ALLOWED_RADCOM_LIB_TARGETS: frozenset[str] = frozenset(
    {
        "OAI.NumberTheory.BSD.RADCOM",
        "OAI.NumberTheory.BSD.RADCOM.Chase",
        "RADCOM",
        "RADCOM.Chase",
    }
)


def _strip_lean_line_comments(text: str) -> str:
    out_lines: list[str] = []
    for ln in text.splitlines():
        idx = ln.find("--")
        out_lines.append(ln[:idx] if idx >= 0 else ln)
    return "\n".join(out_lines)


def audit_radcom_lakefile_scoping(lakefile_text: str) -> dict[str, Any]:
    """Audit `openai/math/lean/lakefile.lean` to guarantee `radcomOptions` is strictly scoped.

    `CNL-20261220-BEA0` §3.4 proved global `radcomOptions` / `respectTransparency = false`
    breaks `SpectralBooks.Wick` (`Wick.lean:577,602,603`). It MUST remain strictly confined
    to `OAI.NumberTheory.BSD.RADCOM` and `OAI.NumberTheory.BSD.RADCOM.Chase` (with
    `precompileModules := true` only on those scoped targets).
    """
    cleaned = _strip_lean_line_comments(lakefile_text or "")
    has_radcom_def = bool(re.search(r"\b(?:private\s+)?def\s+radcomOptions\b", cleaned))

    # Split on ALL column-0 top-level Lake/Lean declarations so `private def radcomOptions`
    # is never swallowed into a preceding `package` or `lean_lib` block.
    top_decl_rx = re.compile(
        r"(?m)^(?:@\[[^\]]+\]\s*)?"
        r"(package|lean_lib|lean_exe|private\s+def|def|require|script|target|meta\s+if|open|import)\s+"
        r"([`A-Za-z0-9_.\-«»\"]+)"
    )
    matches = list(top_decl_rx.finditer(cleaned))

    scoped_radcom_targets: list[str] = []
    precompile_targets: list[str] = []
    global_leak_violations: list[str] = []

    for i, m in enumerate(matches):
        kind = re.sub(r"\s+", " ", m.group(1)).strip()
        raw_name = m.group(2).strip("`\"«»")
        if kind not in ("package", "lean_lib", "lean_exe"):
            continue
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
        body = cleaned[start:end]

        uses_radcom = bool(re.search(r"\bradcomOptions\b", body))
        uses_precompile = bool(re.search(r"\bprecompileModules\s*:=\s*true\b", body))
        uses_respect_false = bool(re.search(r"respectTransparency.*false", body))

        if uses_precompile:
            precompile_targets.append(f"{kind}:{raw_name}")

        if uses_radcom:
            if kind == "lean_lib" and raw_name in _ALLOWED_RADCOM_LIB_TARGETS:
                scoped_radcom_targets.append(raw_name)
            else:
                global_leak_violations.append(f"radcomOptions_leaked_into_{kind}:{raw_name}")

        if uses_precompile and not (kind == "lean_lib" and raw_name in _ALLOWED_RADCOM_LIB_TARGETS):
            global_leak_violations.append(f"precompileModules_leaked_into_{kind}:{raw_name}")

        if uses_respect_false and not (kind == "lean_lib" and raw_name in _ALLOWED_RADCOM_LIB_TARGETS):
            global_leak_violations.append(f"respectTransparency_false_leaked_into_{kind}:{raw_name}")

    # Require radcomOptions definition + RADCOM target presence + zero global leaks.
    violations = list(global_leak_violations)
    if not has_radcom_def:
        violations.append("missing_def_radcomOptions")
    if not scoped_radcom_targets:
        violations.append("no_scoped_RADCOM_target_using_radcomOptions")

    return {
        "ok": len(violations) == 0,
        "has_radcom_options": has_radcom_def,
        "scoped_radcom_targets": sorted(set(scoped_radcom_targets)),
        "precompile_modules_targets": sorted(set(precompile_targets)),
        "global_leak_violations": global_leak_violations,
        "violations": violations,
    }


def assert_radcom_scoping_valid(lakefile_text: str) -> dict[str, Any]:
    res = audit_radcom_lakefile_scoping(lakefile_text)
    if not res["ok"]:
        raise RadcomScopingError(
            f"Scoped radcomOptions audit FAILED: {res['violations']}"
        )
    return res


# ---------------------------------------------------------------------------
# 3. Zero-VM-Secret Guards, GCS V4 Checkpointing & Host `room="engine"` Relay
# ---------------------------------------------------------------------------
def assert_no_vm_secrets_in_payload(
    payload_text: str,
    *,
    context: str = "colab_vm_payload",
    env_vars: Mapping[str, str] | None = None,
) -> None:
    """Fail closed if any Cloudflare token, GCP OAuth2 token, SA key, or 1Password token is present."""
    findings: list[str] = []
    for label, rx in VM_FORBIDDEN_SECRET_PATTERNS:
        m = rx.search(payload_text)
        if m:
            findings.append(f"[{label}] matched in {context}")
    if env_vars:
        for k, v in env_vars.items():
            kl = k.upper()
            if any(bad in kl for bad in ("INGEST_TOKEN", "GOOGLE_APPLICATION_CREDENTIALS", "OP_SERVICE_ACCOUNT", "CLOUDFLARE", "GCP_SA")):
                findings.append(f"[forbidden_env_key] {k} in {context}")
            for label, rx in VM_FORBIDDEN_SECRET_PATTERNS:
                if rx.search(str(v)):
                    findings.append(f"[{label}] matched in env[{k}] of {context}")
    if findings:
        raise VMSecretBoundaryError(
            f"Zero-VM-secret boundary VIOLATED ({context}): {findings[:5]}"
        )


def validate_gcs_checkpoint_object(
    bucket: str,
    run_id: str,
    filename: str,
) -> tuple[str, str]:
    """Validate and return `(bucket, object_path)` strictly under `weakbsd-replay/<run_id>/*`."""
    clean_bucket = (bucket or "").strip()
    if clean_bucket.startswith("gs://"):
        clean_bucket = clean_bucket[5:].strip("/")
    if not BUCKET_NAME_RE.match(clean_bucket):
        raise ValueError(f"Invalid GCS bucket name: {bucket!r}")
    for forbidden in FORBIDDEN_PRODUCTION_BUCKET_SUBSTRINGS:
        if forbidden in clean_bucket.lower():
            raise ValueError(
                f"Refusing to write WeakBSD replay checkpoints into protected bucket matching {forbidden!r}"
            )
    if not RUN_ID_RE.match(run_id or ""):
        raise ValueError(f"Invalid run_id {run_id!r} (expected alphanumeric/._-)")
    if not CHECKPOINT_FILE_RE.match(filename or "") or ".." in filename or "/" in filename or "\\" in filename:
        raise ValueError(f"Invalid checkpoint filename {filename!r}")
    return clean_bucket, f"weakbsd-replay/{run_id}/{filename}"


def mint_gcs_v4_signed_url(
    *,
    sa_json: str,
    bucket: str,
    object_path: str,
    method: str = "PUT",
    content_type: str = "",
    expires_sec: int = 900,
    runner_fn: Callable[..., Any] = subprocess.run,
) -> str:
    """Mint a single-object short-lived GCS V4 Signed URL strictly in host memory via `node:crypto`."""
    if method not in ("GET", "PUT", "HEAD"):
        raise ValueError(f"Unsupported HTTP method for GCS V4 Signed URL: {method!r}")
    if not object_path.startswith("weakbsd-replay/") or ".." in object_path:
        raise ValueError(f"Object path must strictly reside under weakbsd-replay/: {object_path!r}")
    if not (60 <= expires_sec <= 3600):
        raise ValueError(f"expires_sec must be in [60, 3600], got {expires_sec}")
    if not sa_json or "private_key" not in sa_json or "client_email" not in sa_json:
        raise ValueError("Invalid service account JSON for host-side V4 signing")

    req_payload = json.dumps(
        {
            "sa_json": sa_json,
            "method": method,
            "bucket": bucket,
            "object": object_path,
            "content_type": content_type,
            "expires_sec": expires_sec,
        }
    )
    proc = runner_fn(
        ["node", "--input-type=module", "-e", _NODE_V4_SIGNER_JS],
        input=req_payload,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    url = str(parsed.get("url") or "")
    if not url.startswith(f"https://storage.googleapis.com/{bucket}/weakbsd-replay/"):
        raise WeakBSDReplayError("Minted V4 Signed URL failed strict prefix verification")
    if "X-Goog-Algorithm=GOOG4-RSA-SHA256" not in url or "X-Goog-Signature=" not in url:
        raise WeakBSDReplayError("Minted URL missing GOOG4-RSA-SHA256 signature parameters")
    return url


def mint_gcs_v4_signed_url_gcloud(
    *,
    bucket: str,
    object_path: str,
    impersonate_sa: str,
    method: str = "PUT",
    content_type: str = "",
    expires_sec: int = 900,
    runner_fn: Callable[..., Any] = subprocess.run,
) -> str:
    """Alternative host-side single-object GCS V4 Signed URL via `gcloud storage sign-url` IAM SignBlob."""
    if method not in ("GET", "PUT"):
        raise ValueError(f"Unsupported method {method!r}")
    if not object_path.startswith("weakbsd-replay/") or ".." in object_path:
        raise ValueError(f"Object path must reside under weakbsd-replay/: {object_path!r}")
    cmd = [
        "gcloud",
        "storage",
        "sign-url",
        f"gs://{bucket}/{object_path}",
        f"--http-verb={method}",
        f"--duration={expires_sec}s",
        f"--impersonate-service-account={impersonate_sa}",
        "--format=value(signed_url)",
    ]
    if content_type:
        cmd.append(f"--headers=content-type={content_type}")
    proc = runner_fn(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=45,
        check=True,
    )
    url = (proc.stdout or "").strip().splitlines()[-1].strip()
    if not url.startswith("https://storage.googleapis.com/"):
        raise WeakBSDReplayError("gcloud storage sign-url returned unexpected output")
    return url


def verify_gcs_v4_checkpoint_from_host(
    get_url: str,
    *,
    expected_bytes: int,
    expected_sha256: str,
    full_sha256_roundtrip: bool = True,
    urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    """Verify uploaded GCS checkpoint from trusted host via single-object V4 Signed GET URL."""
    if expected_bytes <= 0 or len(expected_sha256) != 64:
        raise ValueError("expected_bytes (>0) and 64-hex expected_sha256 are required")

    if full_sha256_roundtrip:
        req = urllib.request.Request(get_url, method="GET")
        hasher = hashlib.sha256()
        total = 0
        with urlopen_fn(req, timeout=300) as resp:
            status = getattr(resp, "status", 200)
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
                total += len(chunk)
        got_sha = hasher.hexdigest()
        ok = (status == 200) and (total == expected_bytes) and (got_sha == expected_sha256)
        return {
            "ok": ok,
            "mode": "full_sha256_roundtrip",
            "http_status": status,
            "verified_bytes": total,
            "expected_bytes": expected_bytes,
            "verified_sha256": got_sha,
            "sha256_match": got_sha == expected_sha256,
        }

    req = urllib.request.Request(get_url, method="GET", headers={"Range": "bytes=0-15"})
    with urlopen_fn(req, timeout=30) as resp:
        status = getattr(resp, "status", 206)
        cr = resp.headers.get("Content-Range", "")
        # A server that ignores Range answers 200 and gives the size in Content-Length.
        size = cr.rpartition("/")[2] if status == 206 else resp.headers.get("Content-Length", "")
        _ = resp.read(16)
    size_ok = size.strip() == str(expected_bytes)
    return {
        "ok": (status in (200, 206)) and size_ok,
        "mode": "range_head_probe",
        "http_status": status,
        "content_range": cr,
        "expected_bytes": expected_bytes,
        "sha256_match": None,
    }


def resolve_engine_ingest_token(
    *,
    op_item_title: str = "PhysProof Engine Ingest Token",
    op_vault: str = "Bot",
    allow_op_fallback: bool = True,
    runner_fn: Callable[..., Any] = subprocess.run,
) -> str:
    """Resolve `ENGINE_INGEST_TOKEN` strictly on the host (NEVER passed to VM or printed)."""
    for env_key in ("PHYSPROOF_ENGINE_INGEST_TOKEN", "ENGINE_INGEST_TOKEN"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            return val
    if allow_op_fallback:
        op_exe = shutil.which("op") or str(Path.home() / ".local" / "bin" / "op")
        if op_exe and Path(op_exe).exists():
            proc = runner_fn(
                [
                    op_exe,
                    "item",
                    "get",
                    op_item_title,
                    "--vault",
                    op_vault,
                    "--fields",
                    "credential",
                    "--reveal",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            tok = (getattr(proc, "stdout", "") or "").strip()
            if getattr(proc, "returncode", 1) == 0 and tok:
                return tok
    raise WeakBSDReplayError(
        "Missing ENGINE_INGEST_TOKEN (checked PHYSPROOF_ENGINE_INGEST_TOKEN, ENGINE_INGEST_TOKEN, "
        "and headless 1Password Bot vault)."
    )


def resolve_gcs_sa_json_from_host(
    *,
    op_doc_title: str = "",
    op_vault: str = "Bot",
    allow_op_fallback: bool = True,
    runner_fn: Callable[..., Any] = subprocess.run,
) -> str:
    """Resolve host-only GCS V4 signing service account JSON (NEVER sent to VM)."""
    raw_env = (os.environ.get("WEAKBSD_GCS_SA_JSON") or "").strip()
    if raw_env:
        return raw_env
    doc_name = (op_doc_title or os.environ.get("WEAKBSD_GCS_SA_OP_DOC") or "").strip()
    if allow_op_fallback and doc_name:
        op_exe = shutil.which("op") or str(Path.home() / ".local" / "bin" / "op")
        if op_exe and Path(op_exe).exists():
            proc = runner_fn(
                [op_exe, "document", "get", doc_name, "--vault", op_vault],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            out = (getattr(proc, "stdout", "") or "").strip()
            if getattr(proc, "returncode", 1) == 0 and out:
                return out
    return ""


def build_engine_rollup_payload(
    *,
    run_id: str,
    phase: str,
    built_modules: int,
    total_modules: int,
    rss_gib: float,
    ram_gib: float,
    max_lean_vma: int,
    elapsed_s: float,
    est_cu: float,
    last_job: str = "",
    note: str = "",
    room: str = ALLOWED_TELEMETRY_ROOM,
    kind: str = "info",
    active: bool = True,
    model_label: str = "TPU v5e-1 Host Relay",
) -> dict[str, Any]:
    """Build a strictly zero-PII coarse rollup payload locked exclusively to `room="engine"`."""
    if room != ALLOWED_TELEMETRY_ROOM:
        raise ValueError(
            f"WeakBSD replay telemetry MUST target room='engine' ONLY (refused room={room!r}; "
            "room='lab' and room='main' share LIVE_INGEST_TOKEN)"
        )
    if not RUN_ID_RE.match(run_id or ""):
        raise ValueError(f"Invalid run_id {run_id!r}")

    pct = round(100.0 * built_modules / max(1, total_modules), 1)
    parts = [
        f"[WEAKBSD-{phase.upper()}]",
        f"{built_modules}/{total_modules} ({pct}%) .oleans",
        f"RSS {rss_gib:.2f}/{ram_gib:.2f} GiB",
        f"max VMAs {max_lean_vma}/65530 (MMAP=OFF)",
        f"{elapsed_s / 60.0:.1f}m",
        f"est {est_cu:.2f} CU",
    ]
    if last_job:
        parts.append(f"last={last_job[:96]}")
    if note:
        parts.append(note[:160])
    text = " · ".join(parts)

    payload: dict[str, Any] = {
        "session_id": f"weakbsd-{run_id}",
        "active": bool(active),
        "active_module": "OAI.NumberTheory.BSD.WeakBSD",
        "model": model_label,
        "events": [
            {
                "kind": kind,
                "module": "OAI.NumberTheory.BSD.WeakBSD",
                "model": model_label,
                "ts": int(time.time() * 1000),
                "text": text,
            }
        ],
    }
    serialized = json.dumps(payload, ensure_ascii=False)
    assert_zero_pii(serialized, context="weakbsd_engine_rollup_payload")
    return payload


def emit_engine_rollup(
    payload: dict[str, Any],
    *,
    room: str = ALLOWED_TELEMETRY_ROOM,
    endpoint: str = DEFAULT_OBSERVATORY_URL,
    token: str | None = None,
    dry_run: bool = False,
    urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    """Relay a zero-PII progress rollup from the host strictly to `room="engine"`."""
    if room != ALLOWED_TELEMETRY_ROOM:
        raise ValueError(
            f"Refused telemetry room={room!r}: CNL-20261220-BEA0 locks WeakBSD telemetry strictly to room='engine'."
        )
    serialized = json.dumps(payload, ensure_ascii=False)
    assert_zero_pii(serialized, context="weakbsd_engine_rollup_emit")

    parsed = urllib.parse.urlsplit(endpoint)
    q = [(k, v) for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True) if k not in ("room", "log")]
    q.append(("log", "ingest"))
    q.append(("room", ALLOWED_TELEMETRY_ROOM))
    url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path or "/", urllib.parse.urlencode(q), ""))

    if dry_run:
        return {"ok": True, "dry_run": True, "room": ALLOWED_TELEMETRY_ROOM, "url": url, "payload": payload}

    resolved_token = (token or "").strip() or resolve_engine_ingest_token()
    req = urllib.request.Request(
        url,
        data=serialized.encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {resolved_token}",
            "Content-Type": "application/json; charset=utf-8",
            "X-PhysProof-Op": "ingest&room=engine",
            "User-Agent": "physproof-forge-weakbsd-relay/1.0",
        },
    )
    with urlopen_fn(req, timeout=20) as resp:
        status = getattr(resp, "status", 200)
        body = resp.read().decode("utf-8", errors="replace")[:400]
    return {"ok": 200 <= status < 300, "http_status": status, "room": ALLOWED_TELEMETRY_ROOM, "body": body}


# ---------------------------------------------------------------------------
# 4. K2 Kill-Switch Evaluator, ETA Projection & Gate G2-1 Evaluator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class K2Metrics:
    peak_rss_gib: float = 0.0
    radcom_precompile_failed: bool = False
    elapsed_hours: float = 0.0
    projected_total_hours: float = 0.0
    est_cu: float = 0.0
    projected_total_cu: float = 0.0
    net_gcp_usd: float = 0.0


def report_progress(payload: dict[str, Any], *, token: str) -> dict[str, Any]:
    """Send a rollup if possible. A failed status message must not end a paid run."""
    try:
        return emit_engine_rollup(payload, token=token)
    except Exception as exc:
        print(f"[telemetry warn] {type(exc).__name__}: {exc}", flush=True)
        return {"ok": False, "error": type(exc).__name__}


def project_replay_eta(
    *,
    built_modules: int,
    total_modules: int = EXPECTED_WEAKBSD_TOTAL_MODULES,
    elapsed_s: float,
    cu_per_hr: float = TPU_V5E1_CU_PER_HR,
    initial_built: int = 0,
) -> dict[str, float]:
    """Compute wall-clock throughput (`s/mod`), projected total hours, and projected CU."""
    delta_built = built_modules - max(0, initial_built)
    if delta_built <= 0 or elapsed_s <= 0:
        return {
            "sec_per_module": 0.0,
            "modules_per_min": 0.0,
            "elapsed_hours": round(max(0.0, elapsed_s) / 3600.0, 4),
            "projected_total_hours": 0.0,
            "projected_remaining_hours": 0.0,
            "projected_total_cu": 0.0,
        }
    sec_per_mod = elapsed_s / float(delta_built)
    rem_mods = max(0, total_modules - built_modules)
    elapsed_h = elapsed_s / 3600.0
    rem_h = (sec_per_mod * float(rem_mods)) / 3600.0
    proj_total_h = elapsed_h + rem_h
    return {
        "sec_per_module": round(sec_per_mod, 4),
        "modules_per_min": round(60.0 / sec_per_mod, 2),
        "elapsed_hours": round(elapsed_h, 4),
        "projected_total_hours": round(proj_total_h, 3),
        "projected_remaining_hours": round(rem_h, 3),
        "projected_total_cu": round(proj_total_h * cu_per_hr, 3),
    }


def evaluate_k2_kill_switch(metrics: K2Metrics) -> dict[str, Any]:
    """Evaluate ratified `CNL-20261220-BEA0` §5 Kill Criterion `K2` fail-closed."""
    reasons: list[str] = []
    if metrics.peak_rss_gib > K2_MAX_RSS_GIB:
        reasons.append(f"k2_rss_cap_exceeded:{metrics.peak_rss_gib:.2f}GiB>{K2_MAX_RSS_GIB:.1f}GiB")
    if metrics.radcom_precompile_failed:
        reasons.append("k2_radcom_precompile_failed")
    if metrics.elapsed_hours > K2_MAX_HOURS:
        reasons.append(f"k2_elapsed_hours_exceeded:{metrics.elapsed_hours:.2f}h>{K2_MAX_HOURS:.1f}h")
    if metrics.projected_total_hours > K2_MAX_HOURS:
        reasons.append(
            f"k2_projected_hours_exceeded:{metrics.projected_total_hours:.2f}h>{K2_MAX_HOURS:.1f}h"
        )
    if metrics.est_cu > K2_MAX_CU:
        reasons.append(f"k2_cu_cap_exceeded:{metrics.est_cu:.2f}CU>{K2_MAX_CU:.1f}CU")
    if metrics.projected_total_cu > K2_MAX_CU:
        reasons.append(
            f"k2_projected_cu_exceeded:{metrics.projected_total_cu:.2f}CU>{K2_MAX_CU:.1f}CU"
        )
    if metrics.net_gcp_usd > K2_MAX_NET_GCP_USD:
        reasons.append(f"k2_gcp_spend_cap_exceeded:${metrics.net_gcp_usd:.2f}>${K2_MAX_NET_GCP_USD:.2f}")

    triggered = len(reasons) > 0
    return {
        "triggered": triggered,
        "reasons": reasons,
        "action": "ABORT_AND_STOP_VM" if triggered else "CONTINUE",
        "thresholds": {
            "max_rss_gib": K2_MAX_RSS_GIB,
            "max_hours": K2_MAX_HOURS,
            "max_cu": K2_MAX_CU,
            "max_net_gcp_usd": K2_MAX_NET_GCP_USD,
        },
    }


def evaluate_g2_1_canary_gate(
    *,
    build_rc: int,
    built_modules: int,
    peak_rss_gib: float,
    peak_lean_vma: int,
    radcom_scoping_ok: bool,
    radcom_precompile_failed: bool,
    checkpoint_sha256_verified: bool,
    zero_vm_secrets_verified: bool,
    engine_room_heartbeat_ok: bool,
    projected_total_hours: float,
    projected_total_cu: float,
    net_gcp_usd: float = 0.0,
    min_modules: int = G2_1_MIN_MODULES,
) -> dict[str, Any]:
    """Evaluate every mandatory Gate `G2-1` pass criterion (`CNL-20261220-BEA0` §5)."""
    k2 = evaluate_k2_kill_switch(
        K2Metrics(
            peak_rss_gib=peak_rss_gib,
            radcom_precompile_failed=radcom_precompile_failed,
            projected_total_hours=projected_total_hours,
            projected_total_cu=projected_total_cu,
            net_gcp_usd=net_gcp_usd,
        )
    )
    failures: list[str] = []
    if build_rc != 0:
        failures.append(f"build_rc_nonzero:{build_rc}")
    if built_modules < min_modules:
        failures.append(f"insufficient_modules_compiled:{built_modules}<{min_modules}")
    if peak_rss_gib > G2_1_MAX_RSS_GIB:
        failures.append(f"peak_rss_exceeded_g2_1:{peak_rss_gib:.2f}GiB>{G2_1_MAX_RSS_GIB:.1f}GiB")
    if peak_lean_vma >= G2_1_MAX_LEAN_VMAS:
        failures.append(f"peak_vma_exceeded_g2_1:{peak_lean_vma}>={G2_1_MAX_LEAN_VMAS}")
    if not radcom_scoping_ok:
        failures.append("radcom_scoping_audit_failed")
    if radcom_precompile_failed:
        failures.append("radcom_precompile_failed")
    if not checkpoint_sha256_verified:
        failures.append("checkpoint_sha256_roundtrip_unverified")
    if not zero_vm_secrets_verified:
        failures.append("zero_vm_secrets_unverified")
    if not engine_room_heartbeat_ok:
        failures.append("engine_room_heartbeat_failed")
    if k2["triggered"]:
        failures.extend(k2["reasons"])

    return {
        "passed": len(failures) == 0,
        "status": "G2_1_PASSED" if len(failures) == 0 else "G2_1_FAILED",
        "failures": failures,
        "k2": k2,
    }


# ---------------------------------------------------------------------------
# 5. Sibling-Session Protection (`m-hm-ase1a0-18vxs6hp1w5sh` Locked Safe)
# ---------------------------------------------------------------------------
def parse_colab_sessions_output(stdout: str) -> tuple[str, ...]:
    """Parse session aliases and endpoint IDs from `bitflux-colab --slot <slot> sessions` output."""
    found: list[str] = []
    for ln in (stdout or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        # Typical formats:
        #   `[?] m-hm-ase1a0-18vxs6hp1w5sh | Hardware: CPU | ...`
        #   `[exp-weakbsd-replay-u1] tpu-v5e1-s-r-... | Hardware: V5E1 | ...`
        m = re.search(r"^(?:\[([^\]]+)\]\s+)?([A-Za-z0-9][A-Za-z0-9._-]{2,63})\s*\|", s)
        if m:
            alias = (m.group(1) or "").strip()
            endpoint_id = m.group(2).strip()
            if alias and alias != "?":
                found.append(alias)
            found.append(endpoint_id)
    return tuple(dict.fromkeys(found))


def assert_weakbsd_session_safe(
    target_session: str,
    *,
    action: str,
    pre_existing_sessions: Iterable[str] = (),
    owned_sessions: Iterable[str] = (),
) -> None:
    """Fail closed before touching, colliding with, or stopping any sibling session."""
    if action not in ("new", "exec", "stop"):
        raise ValueError(f"Unsupported session action {action!r}")
    if not SESSION_NAME_RE.match(target_session or ""):
        raise SiblingSessionProtectionError(f"Invalid session name: {target_session!r}")

    pre_set = {s.strip() for s in pre_existing_sessions if s and s.strip()}
    owned_set = {s.strip() for s in owned_sessions if s and s.strip()}

    if target_session in PROTECTED_SIBLING_SESSIONS or any(
        target_session.startswith(pref) for pref in PROTECTED_SIBLING_PREFIXES
    ):
        raise SiblingSessionProtectionError(
            f"Refused {action!r} on protected sibling session {target_session!r} "
            "(pre-existing U1 CPU / PhysProof sibling sessions are strictly untouchable)"
        )

    if not target_session.startswith(ALLOWED_SESSION_PREFIX):
        raise SiblingSessionProtectionError(
            f"Refused {action!r} on {target_session!r}: WeakBSD runner only operates on "
            f"{ALLOWED_SESSION_PREFIX}* dedicated sessions"
        )

    if action == "new" and target_session in pre_set and target_session not in owned_set:
        raise SiblingSessionProtectionError(
            f"Refused 'new' on pre-existing session {target_session!r} (collision)"
        )

    if action == "stop" and target_session in pre_set and target_session not in owned_set:
        raise SiblingSessionProtectionError(
            f"Refused 'stop' on unowned pre-existing session {target_session!r}"
        )


# ---------------------------------------------------------------------------
# 6. Plan Builder & Detached Full-Replay Script Renderer
# ---------------------------------------------------------------------------
def build_replay_plan(
    *,
    run_id: str,
    slot: str = DEFAULT_SLOT,
    session_name: str = DEFAULT_SESSION_NAME,
    jobs: int = DEFAULT_JOBS,
    gcs_bucket: str = "",
    pre_existing_sessions: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate and emit a zero-PII execution plan for `CNL-20261220-BEA0` Wave 2."""
    if slot not in ALLOWED_SLOTS:
        raise ValueError(f"slot must be one of {ALLOWED_SLOTS}, got {slot!r}")
    if not RUN_ID_RE.match(run_id or ""):
        raise ValueError(f"Invalid run_id {run_id!r}")
    if not (1 <= jobs <= 24):
        raise ValueError(f"jobs must be in [1, 24], got {jobs}")

    assert_weakbsd_session_safe(
        session_name,
        action="new",
        pre_existing_sessions=pre_existing_sessions,
    )
    ckpt_prefix = ""
    if gcs_bucket:
        clean_b, obj = validate_gcs_checkpoint_object(gcs_bucket, run_id, "ckpt-001.tar.zst")
        ckpt_prefix = f"gs://{clean_b}/{obj.rsplit('/', 1)[0]}/*"

    plan: dict[str, Any] = {
        "schema": SCHEMA_REPLAY_PLAN,
        "kernel_authority": KERNEL_AUTHORITY,
        "council_id": "CNL-20261220-BEA0",
        "run_id": run_id,
        "slot": slot,
        "session_name": session_name,
        "hardware": {
            "accelerator": REQUIRED_TPU_VARIANT,
            "cu_per_hr": TPU_V5E1_CU_PER_HR,
            "ram_gib": TPU_V5E1_RAM_GIB,
            "jobs": jobs,
        },
        "pinned_sources": {
            "repo": OPENAI_MATH_REPO_URL,
            "commit_sha": OPENAI_MATH_PINNED_SHA,
            "lean_toolchain": PINNED_LEAN_TOOLCHAIN,
            "mathlib_sha_prefix": UNPATCHED_MATHLIB_SHA_PREFIX,
        },
        "targets": {
            "g2_1_canary": list(CANARY_REQUIRED_TARGETS),
            "full_replay": list(FULL_REPLAY_TARGETS),
            "axiom_audit_theorem": WEAKBSD_MAIN_THEOREM,
        },
        "security": {
            "zero_vm_secrets": True,
            "telemetry_room": ALLOWED_TELEMETRY_ROOM,
            "checkpoint_prefix": ckpt_prefix,
            "protected_siblings": sorted(PROTECTED_SIBLING_SESSIONS),
            "pre_existing_sessions_snapshot": list(pre_existing_sessions),
        },
        "k2_kill_criteria": {
            "max_rss_gib": K2_MAX_RSS_GIB,
            "max_hours": K2_MAX_HOURS,
            "max_cu": K2_MAX_CU,
            "max_net_gcp_usd": K2_MAX_NET_GCP_USD,
            "abort_on_radcom_precompile_fail": True,
        },
    }
    assert_zero_pii(json.dumps(plan, sort_keys=True), context="weakbsd_replay_plan")
    return plan


def render_detached_full_replay_script(
    *,
    proj_dir: str,
    run_id: str,
    targets: Sequence[str] = FULL_REPLAY_TARGETS,
    jobs: int = DEFAULT_JOBS,
    max_hours: float = K2_MAX_HOURS,
    max_rss_gib: float = K2_MAX_RSS_GIB,
    ckpt_interval_s: int = CHECKPOINT_INTERVAL_SECONDS,
    shim_so_path: str = "/tmp/libolean_nommap.so",
    theorem_name: str = WEAKBSD_MAIN_THEOREM,
    run_axiom_audit: bool = True,
) -> str:
    """Render detached in-VM bash script with K2 RSS/TTL watchdog, periodic local staging & `#print axioms`.

    Zero credentials, tokens, or signed URLs are embedded in this script.
    """
    if not RUN_ID_RE.match(run_id or ""):
        raise ValueError(f"Invalid run_id {run_id!r}")
    if not (1 <= jobs <= 24):
        raise ValueError(f"jobs must be in [1, 24], got {jobs}")
    if not targets:
        raise ValueError("targets must be non-empty")

    max_secs = int(math.floor(max_hours * 3600))
    max_rss_kb = int(math.floor(max_rss_gib * 1024 * 1024))
    tgt_str = " ".join(targets)
    log_p = f"/tmp/weakbsd_{run_id}.log"
    rc_p = f"/tmp/weakbsd_{run_id}.rc"
    status_p = f"/tmp/weakbsd_{run_id}.status"
    axioms_p = f"/tmp/weakbsd_{run_id}_axioms.txt"
    wd_pid_p = f"/tmp/weakbsd_{run_id}_watchdog.pid"
    ckpt_dir = f"/tmp/weakbsd_{run_id}_ckpts"

    if run_axiom_audit:
        post_build_block = f"""if [ "$BUILD_RC" -eq 0 ]; then
  cat > /tmp/audit_weakbsd_{run_id}.lean << 'EOF_LEAN'
import OAI.NumberTheory.BSD.WeakBSD
#print axioms {theorem_name}
#check @{theorem_name}
EOF_LEAN
  lake env lean /tmp/audit_weakbsd_{run_id}.lean > "$AXIOMS_P" 2>&1
  AX_RC=$?
  echo "=== WEAKBSD AXIOM AUDIT EXIT rc=$AX_RC ==="
  cat "$AXIOMS_P"
  if [ "$AX_RC" -eq 0 ]; then
    echo "PASSED" > "$STATUS_P"
  else
    echo "AXIOM_AUDIT_FAILED" > "$STATUS_P"
    BUILD_RC=$AX_RC
  fi
else
  if [ "$(cat "$STATUS_P" 2>/dev/null || echo RUNNING)" = "RUNNING" ]; then
    echo "BUILD_FAILED_RC_$BUILD_RC" > "$STATUS_P"
  fi
fi"""
    else:
        post_build_block = """if [ "$BUILD_RC" -eq 0 ]; then
  echo "PASSED" > "$STATUS_P"
else
  if [ "$(cat "$STATUS_P" 2>/dev/null || echo RUNNING)" = "RUNNING" ]; then
    echo "BUILD_FAILED_RC_$BUILD_RC" > "$STATUS_P"
  fi
fi"""

    script = f"""#!/usr/bin/env bash
set -uo pipefail
export PATH="/root/.elan/bin:$PATH"
export LD_PRELOAD="{shim_so_path}"
export GLIBC_TUNABLES="{GLIBC_TUNABLES_MMAP_OFF}"
export WEAKBSD_MAX_PROCS="{jobs}"
export LEAN_NUM_THREADS="{jobs}"

PROJ_DIR="{proj_dir}"
LOG_P="{log_p}"
RC_P="{rc_p}"
STATUS_P="{status_p}"
AXIOMS_P="{axioms_p}"
WD_PID_P="{wd_pid_p}"
CKPT_DIR="{ckpt_dir}"
MAX_SECS={max_secs}
MAX_RSS_KB={max_rss_kb}
CKPT_INTERVAL={ckpt_interval_s}
START_EPOCH=$(date +%s)

mkdir -p "$CKPT_DIR"
echo "RUNNING" > "$STATUS_P"
echo "=== WEAKBSD DETACHED REPLAY START run_id={run_id} jobs={jobs} targets={tgt_str} ==="

# Detached in-VM K2 watchdog (hard kill at > {max_hours}h or > {max_rss_gib} GiB RSS + 45m local ckpt marker)
(
  LAST_CKPT=$START_EPOCH
  CKPT_IDX=0
  while true; do
    sleep 30
    NOW=$(date +%s)
    ELAPSED=$((NOW - START_EPOCH))
    MEM_TOT=$(awk '/^MemTotal:/ {{print $2}}' /proc/meminfo 2>/dev/null || echo 0)
    MEM_AVAIL=$(awk '/^MemAvailable:/ {{print $2}}' /proc/meminfo 2>/dev/null || echo 0)
    USED_KB=$((MEM_TOT - MEM_AVAIL))
    if [ "$USED_KB" -gt "$MAX_RSS_KB" ]; then
      echo "=== K2 WATCHDOG ABORT: USED_KB=$USED_KB > MAX_RSS_KB=$MAX_RSS_KB ===" >> "$LOG_P"
      echo "ABORTED_K2_RSS" > "$STATUS_P"
      echo 137 > "$RC_P"
      pkill -9 -x lake 2>/dev/null || true
      pkill -9 -x lean 2>/dev/null || true
      exit 0
    fi
    if [ "$ELAPSED" -ge "$MAX_SECS" ]; then
      echo "=== K2 WATCHDOG ABORT: ELAPSED=$ELAPSED >= MAX_SECS=$MAX_SECS ===" >> "$LOG_P"
      echo "ABORTED_K2_TIME" > "$STATUS_P"
      echo 124 > "$RC_P"
      pkill -9 -x lake 2>/dev/null || true
      pkill -9 -x lean 2>/dev/null || true
      exit 0
    fi
    if [ $((NOW - LAST_CKPT)) -ge "$CKPT_INTERVAL" ]; then
      CKPT_IDX=$((CKPT_IDX + 1))
      LAST_CKPT=$NOW
      echo "=== WATCHDOG_HEARTBEAT idx=$CKPT_IDX elapsed=$ELAPSED used_kb=$USED_KB ===" >> "$LOG_P"
    fi
    if [ -f "$RC_P" ]; then
      exit 0
    fi
  done
) &
WD_PID=$!
echo "$WD_PID" > "$WD_PID_P"

cd "$PROJ_DIR"
taskset -c 0-{max(0, jobs - 1)} lake build {tgt_str}
BUILD_RC=$?
echo "=== WEAKBSD LAKE BUILD EXIT rc=$BUILD_RC ==="

{post_build_block}

echo "$BUILD_RC" > "$RC_P"
kill "$WD_PID" 2>/dev/null || true
exit "$BUILD_RC"
"""
    assert_no_vm_secrets_in_payload(script, context="detached_full_replay_script")
    return script


# ---------------------------------------------------------------------------
# 7. Host-Side Colab CLI Control (`bitflux-colab --slot <slot> --no-stream`)
# ---------------------------------------------------------------------------
def _bitflux_colab_cmd(slot: str) -> list[str]:
    if slot not in ALLOWED_SLOTS:
        raise ValueError(f"Unsupported slot {slot!r}")
    bf = shutil.which("bitflux-colab") or str(Path.home() / ".local" / "bin" / "bitflux-colab")
    # `--no-stream` guarantees bitflux-colab never auto-streams to room="main"/"lab".
    return [bf, "--slot", slot, "--no-stream", "--"]


def list_slot_sessions(slot: str = DEFAULT_SLOT, *, timeout_s: int = 45) -> tuple[str, ...]:
    proc = subprocess.run(
        _bitflux_colab_cmd(slot) + ["sessions"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise WeakBSDReplayError(f"Cannot list the sessions on slot={slot} (rc={proc.returncode})")
    return parse_colab_sessions_output(proc.stdout + "\n" + proc.stderr)


def colab_exec_python(
    session: str,
    code: str,
    *,
    slot: str = DEFAULT_SLOT,
    timeout_s: int = 180,
    pre_existing_sessions: Iterable[str] = (),
    owned_sessions: Iterable[str] = (),
) -> tuple[int, str, str]:
    assert_weakbsd_session_safe(
        session,
        action="exec",
        pre_existing_sessions=pre_existing_sessions,
        owned_sessions=owned_sessions,
    )
    assert_no_vm_secrets_in_payload(code, context=f"colab_exec_python:{session}")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tf_path = tf.name
    try:
        proc = subprocess.run(
            _bitflux_colab_cmd(slot)
            + ["exec", "--timeout", str(max(60, timeout_s - 10)), "-s", session, "-f", tf_path],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"
    finally:
        Path(tf_path).unlink(missing_ok=True)


def weakbsd_machine(session: str, slot: str) -> PaidSession:
    assert_weakbsd_session_safe(session, action="stop", owned_sessions=(session,))
    return PaidSession(slot=slot, name=session, base_cmd=_bitflux_colab_cmd(slot))


def provision_tpu_v5e1_session(machine: PaidSession, *, pre_existing_sessions: Sequence[str]) -> str:
    """Provision a fresh `TPU v5e-1` session (`V5E1` ONLY — never silently falls back to GPU).

    Call it inside the `try` whose `finally` stops the machine.
    """
    assert_weakbsd_session_safe(machine.name, action="new", pre_existing_sessions=pre_existing_sessions)
    machine.check_before_start()
    # Use standard tunnel API directly (`--public-api` can hang or return 403 on colab-cli).
    proc = machine.new(["--tpu", REQUIRED_TPU_VARIANT])
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    if proc.returncode == 0:
        return combined
    raise WeakBSDReplayError(
        f"TPU {REQUIRED_TPU_VARIANT} provisioning failed on slot={machine.slot} session={machine.name} "
        f"(rc={proc.returncode}; NOT falling back to GPU): {combined[-600:]}"
    )


def stop_session_safely(
    session: str,
    *,
    slot: str = DEFAULT_SLOT,
    pre_existing_sessions: Iterable[str] = (),
    owned_sessions: Iterable[str] = (),
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Stop ONLY an explicitly owned `exp-weakbsd-*` session; refuse any protected sibling."""
    assert_weakbsd_session_safe(
        session,
        action="stop",
        pre_existing_sessions=pre_existing_sessions,
        owned_sessions=owned_sessions,
    )
    proc = subprocess.run(
        _bitflux_colab_cmd(slot) + ["stop", "-s", session],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=False,
    )
    return {
        "ok": proc.returncode == 0,
        "rc": proc.returncode,
        "session": session,
        "slot": slot,
        "stdout": proc.stdout.strip()[-300:],
        "stderr": proc.stderr.strip()[-300:],
    }


def setup_weakbsd_vm(
    session: str,
    *,
    slot: str = DEFAULT_SLOT,
    jobs: int = DEFAULT_JOBS,
    owned_sessions: Iterable[str] = (),
    timeout_s: int = 900,
) -> dict[str, Any]:
    """Bootstrap stock Lean `v4.34.1`, `openai/math @ 25d68c07`, unpatched Mathlib cache & C shim."""
    shim_c = generate_olean_nommap_shim_c()
    shim_b64 = base64.b64encode(shim_c.encode("utf-8")).decode("ascii")

    setup_py = f"""
import base64, json, os, re, shutil, subprocess, time
from pathlib import Path

t0 = time.time()
Path("/tmp/olean_nommap.c").write_bytes(base64.b64decode({shim_b64!r}))
subprocess.run(
    ["gcc", "-shared", "-fPIC", "-O2", "/tmp/olean_nommap.c", "-o", "/tmp/libolean_nommap.so", "-ldl", "-lpthread"],
    check=True,
)

cpus = os.cpu_count() or 0
mem_kb = int(re.search(r"MemTotal:\\s+(\\d+)", Path("/proc/meminfo").read_text()).group(1))
max_map = int(Path("/proc/sys/vm/max_map_count").read_text().strip())

if not shutil.which("zstd"):
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "zstd"], check=False)

env = os.environ.copy()
env["PATH"] = "/root/.elan/bin:" + env.get("PATH", "")
if not Path("/root/.elan/bin/elan").exists():
    subprocess.run(
        ["bash", "-lc", "curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none"],
        check=True,
    )

work = Path("/content/weakbsd")
repo = work / "openai-math"
proj_dir = repo / "lean"
if not (proj_dir / "lakefile.lean").exists():
    work.mkdir(parents=True, exist_ok=True)
    if repo.exists():
        shutil.rmtree(repo)
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", {OPENAI_MATH_REPO_URL!r}], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "core.sparseCheckout", "true"], check=True)
    subprocess.run(["git", "-C", str(repo), "sparse-checkout", "init", "--cone"], check=True)
    subprocess.run(["git", "-C", str(repo), "sparse-checkout", "set", "lean"], check=True)
    subprocess.run(["git", "-C", str(repo), "fetch", "--depth", "1", "origin", {OPENAI_MATH_PINNED_SHA!r}], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "FETCH_HEAD"], check=True)

head_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
tc = (proj_dir / "lean-toolchain").read_text(encoding="utf-8").strip()
lakefile_txt = (proj_dir / "lakefile.lean").read_text(encoding="utf-8", errors="replace")
lakefile_b64 = base64.b64encode(lakefile_txt.encode("utf-8")).decode("ascii")

os.chdir(str(proj_dir))
mathlib_olean = proj_dir / ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean"
if mathlib_olean.exists():
    upd_rc, cache_rc = 0, 0
else:
    r_upd = subprocess.run(["lake", "update"], env=env, capture_output=True, text=True)
    upd_rc = r_upd.returncode
    r_cache = subprocess.run(["lake", "exe", "cache", "get"], env=env, capture_output=True, text=True)
    cache_rc = r_cache.returncode

mathlib_dir = proj_dir / ".lake/packages/mathlib"
mathlib_sha = ""
if mathlib_dir.exists():
    try:
        mathlib_sha = subprocess.check_output(["git", "-C", str(mathlib_dir), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        mathlib_sha = ""

mathlib_oleans = sum(1 for _ in (mathlib_dir / ".lake/build/lib/lean").rglob("*.olean")) if (mathlib_dir / ".lake/build/lib/lean").exists() else 0

Path("/tmp/shim_smoke.lean").write_text("import Mathlib.Data.Nat.Basic\\n#check Nat.add_comm\\n", encoding="utf-8")
shim_env = env.copy()
shim_env["LD_PRELOAD"] = "/tmp/libolean_nommap.so"
shim_env["GLIBC_TUNABLES"] = {GLIBC_TUNABLES_MMAP_OFF!r}
shim_env["WEAKBSD_MAX_PROCS"] = str({jobs})
r_shim = subprocess.run(["lake", "env", "lean", "/tmp/shim_smoke.lean"], env=shim_env, capture_output=True, text=True, timeout=120)

# Verify candidate target files exist
targets_present = {{}}
for mod in {list(CANARY_REQUIRED_TARGETS) + list(FULL_REPLAY_TARGETS)!r}:
    rel = mod.replace(".", "/") + ".lean"
    targets_present[mod] = (proj_dir / rel).exists()

info = {{
    "cpus": cpus,
    "ram_gib": round(mem_kb / (1024 * 1024), 2),
    "vm_max_map_count": max_map,
    "proj_dir": str(proj_dir),
    "head_sha": head_sha,
    "toolchain": tc,
    "mathlib_sha": mathlib_sha,
    "mathlib_oleans": mathlib_oleans,
    "lake_update_rc": upd_rc,
    "lake_cache_rc": cache_rc,
    "shim_smoke_rc": r_shim.returncode,
    "targets_present": targets_present,
    "lakefile_b64": lakefile_b64,
    "setup_dt_s": round(time.time() - t0, 1),
}}
print("SETUP_JSON:" + json.dumps(info), flush=True)
"""
    rc, out, err = colab_exec_python(
        session,
        setup_py,
        slot=slot,
        timeout_s=timeout_s,
        owned_sessions=owned_sessions,
    )
    if rc != 0:
        raise WeakBSDReplayError(f"VM setup failed rc={rc}: {(err or out)[-800:]}")
    setup_info: dict[str, Any] | None = None
    for ln in out.splitlines():
        if ln.startswith("SETUP_JSON:"):
            setup_info = json.loads(ln[len("SETUP_JSON:") :])
            break
    if not setup_info:
        raise WeakBSDReplayError(f"Missing SETUP_JSON from VM setup: {out[-500:]}")

    # Audit scoped `radcomOptions` strictly on the host!
    lakefile_txt = base64.b64decode(setup_info.pop("lakefile_b64")).decode("utf-8", errors="replace")
    radcom_audit = assert_radcom_scoping_valid(lakefile_txt)
    setup_info["radcom_audit"] = radcom_audit

    if setup_info["head_sha"] != OPENAI_MATH_PINNED_SHA:
        raise WeakBSDReplayError(
            f"Commit SHA mismatch: expected {OPENAI_MATH_PINNED_SHA}, got {setup_info['head_sha']}"
        )
    if setup_info["toolchain"] != PINNED_LEAN_TOOLCHAIN:
        raise WeakBSDReplayError(
            f"Toolchain mismatch: expected {PINNED_LEAN_TOOLCHAIN}, got {setup_info['toolchain']}"
        )
    if not setup_info["mathlib_sha"].startswith(UNPATCHED_MATHLIB_SHA_PREFIX):
        raise WeakBSDReplayError(
            f"Unpatched Mathlib SHA mismatch: expected prefix {UNPATCHED_MATHLIB_SHA_PREFIX}, got {setup_info['mathlib_sha']}"
        )
    if setup_info["shim_smoke_rc"] != 0:
        raise WeakBSDReplayError(f"LD_PRELOAD MMAP=OFF smoke test failed rc={setup_info['shim_smoke_rc']}")

    return setup_info


def poll_vm_status(
    session: str,
    *,
    proj_dir: str,
    run_id: str,
    slot: str = DEFAULT_SLOT,
    owned_sessions: Iterable[str] = (),
    timeout_s: int = 75,
) -> dict[str, Any]:
    poll_py = f"""
import json, re
from pathlib import Path

log_p = Path("/tmp/weakbsd_{run_id}.log")
rc_p = Path("/tmp/weakbsd_{run_id}.rc")
status_p = Path("/tmp/weakbsd_{run_id}.status")
pid_p = Path("/tmp/weakbsd_{run_id}.pid")
axioms_p = Path("/tmp/weakbsd_{run_id}_axioms.txt")

mem_info = Path("/proc/meminfo").read_text()
mem_tot = int(re.search(r"MemTotal:\\s+(\\d+)", mem_info).group(1))
mem_avail = int(re.search(r"MemAvailable:\\s+(\\d+)", mem_info).group(1))
used_gib = round((mem_tot - mem_avail) / (1024 * 1024), 2)
ram_gib = round(mem_tot / (1024 * 1024), 2)

max_lean_vma = 0
lean_procs = 0
lake_procs = 0
for pid_dir in Path("/proc").iterdir():
    if not pid_dir.name.isdigit():
        continue
    try:
        comm = (pid_dir / "comm").read_text().strip()
        if comm == "lean":
            lean_procs += 1
            v = (pid_dir / "maps").read_bytes().count(b"\\n")
            if v > max_lean_vma:
                max_lean_vma = v
        elif comm == "lake":
            lake_procs += 1
    except OSError:
        pass

oai_build = Path({proj_dir!r}) / ".lake/build/lib/lean"
built_oleans = sum(1 for _ in oai_build.rglob("*.olean")) if oai_build.exists() else 0

tail = ""
last_job = ""
radcom_precompile_failed = False
if log_p.exists():
    raw = log_p.read_bytes()
    tail = raw[-4000:].decode("utf-8", errors="replace")
    m = re.findall(r"\\[(\\d+/\\d+)\\]\\s+(?:Built|Building)\\s+([^\\s(]+)", tail)
    if m:
        last_job = f"{{m[-1][0]}} {{m[-1][1]}}"
    full_tail = raw[-32000:].decode("utf-8", errors="replace")
    if re.search(r"RADCOM.*error:|error:.*RADCOM|precompileModules.*failed|failed to load shared library", full_tail, re.I):
        radcom_precompile_failed = True

rc_val = None
if rc_p.exists():
    t = rc_p.read_text().strip()
    if t:
        rc_val = int(t)

status_val = status_p.read_text().strip() if status_p.exists() else ""
pid_val = int(pid_p.read_text().strip()) if pid_p.exists() and pid_p.read_text().strip().isdigit() else None
axioms_txt = axioms_p.read_text(encoding="utf-8", errors="replace")[:4000] if axioms_p.exists() else ""

print("STATUS_JSON:" + json.dumps({{
    "rc": rc_val,
    "status": status_val,
    "pid": pid_val,
    "used_gib": used_gib,
    "ram_gib": ram_gib,
    "lean_procs": lean_procs,
    "lake_procs": lake_procs,
    "max_lean_vma": max_lean_vma,
    "built_oleans": built_oleans,
    "last_job": last_job,
    "radcom_precompile_failed": radcom_precompile_failed,
    "tail_excerpt": tail[-1600:],
    "axioms_excerpt": axioms_txt,
}}))
"""
    rc, out, err = colab_exec_python(
        session,
        poll_py,
        slot=slot,
        timeout_s=timeout_s,
        owned_sessions=owned_sessions,
    )
    if rc != 0:
        return {"error": f"poll_rc={rc}: {(err or out)[-300:]}"}
    for ln in out.splitlines():
        if ln.startswith("STATUS_JSON:"):
            return json.loads(ln[len("STATUS_JSON:") :])
    return {"error": f"missing_STATUS_JSON: {out[-300:]}"}


def upload_and_verify_checkpoint(
    session: str,
    *,
    proj_dir: str,
    bucket: str,
    run_id: str,
    ckpt_idx: int,
    slot: str = DEFAULT_SLOT,
    sa_json: str = "",
    impersonate_sa: str = "",
    full_sha256_roundtrip: bool = True,
    owned_sessions: Iterable[str] = (),
) -> dict[str, Any]:
    """Zero-VM-secret checkpoint upload via host-minted GCS V4 Signed URL (or host-pull fallback)."""
    filename = f"ckpt-{ckpt_idx:03d}.tar.zst"
    clean_bucket, obj_path = validate_gcs_checkpoint_object(bucket, run_id, filename)

    put_url = ""
    get_url = ""
    sign_mode = "host_pull_upload"
    if sa_json:
        put_url = mint_gcs_v4_signed_url(
            sa_json=sa_json,
            bucket=clean_bucket,
            object_path=obj_path,
            method="PUT",
            content_type="application/octet-stream",
            expires_sec=900,
        )
        get_url = mint_gcs_v4_signed_url(
            sa_json=sa_json,
            bucket=clean_bucket,
            object_path=obj_path,
            method="GET",
            content_type="",
            expires_sec=900,
        )
        sign_mode = "gcs_v4_signed_url_node_crypto"
    elif impersonate_sa:
        put_url = mint_gcs_v4_signed_url_gcloud(
            bucket=clean_bucket,
            object_path=obj_path,
            impersonate_sa=impersonate_sa,
            method="PUT",
            content_type="application/octet-stream",
            expires_sec=900,
        )
        get_url = mint_gcs_v4_signed_url_gcloud(
            bucket=clean_bucket,
            object_path=obj_path,
            impersonate_sa=impersonate_sa,
            method="GET",
            content_type="",
            expires_sec=900,
        )
        sign_mode = "gcs_v4_signed_url_gcloud_impersonate"

    if put_url:
        up_py = f"""
import hashlib, json, subprocess, time
from pathlib import Path

t0 = time.time()
tar_p = Path("/tmp/weakbsd_ckpt_{ckpt_idx:03d}.tar.zst")
tar_p.unlink(missing_ok=True)
build_dir = Path({proj_dir!r}) / ".lake/build/lib/lean"
if not build_dir.exists():
    print("CKPT_JSON:" + json.dumps({{"ok": False, "error": "missing_build_dir"}}))
    raise SystemExit(0)
subprocess.run(["tar", "-C", str(build_dir), "-I", "zstd -3 -T2", "-cf", str(tar_p), "."], check=True)
hasher = hashlib.sha256()
size = 0
with tar_p.open("rb") as fh:
    while True:
        chunk = fh.read(1024 * 1024)
        if not chunk:
            break
        hasher.update(chunk)
        size += len(chunk)
sha = hasher.hexdigest()
r = subprocess.run(
    [
        "curl", "-sS", "-f", "-X", "PUT",
        "-H", "Content-Type: application/octet-stream",
        "--upload-file", str(tar_p),
        {put_url!r},
    ],
    capture_output=True, text=True, timeout=600,
)
tar_p.unlink(missing_ok=True)
print("CKPT_JSON:" + json.dumps({{
    "ok": r.returncode == 0,
    "bytes": size,
    "sha256": sha,
    "dt_s": round(time.time() - t0, 1),
    "err": r.stderr[-250:] if r.returncode != 0 else "",
}}))
"""
        rc, out, err = colab_exec_python(
            session,
            up_py,
            slot=slot,
            timeout_s=660,
            owned_sessions=owned_sessions,
        )
        info: dict[str, Any] = {"ok": False, "error": f"exec_rc={rc} {err[-200:]}"}
        for ln in out.splitlines():
            if ln.startswith("CKPT_JSON:"):
                info = json.loads(ln[len("CKPT_JSON:") :])
                break
        info["transport"] = sign_mode
        info["zero_vm_secrets"] = True
        info["object_path"] = obj_path
        if info.get("ok"):
            host_ver = verify_gcs_v4_checkpoint_from_host(
                get_url,
                expected_bytes=int(info["bytes"]),
                expected_sha256=str(info["sha256"]),
                full_sha256_roundtrip=full_sha256_roundtrip,
            )
            info["host_verification"] = host_ver
            info["ok"] = bool(host_ver.get("ok"))
            # None: only the size was checked, nothing was hashed on the host.
            info["sha256_roundtrip_ok"] = info["ok"] if full_sha256_roundtrip else None
        else:
            info["sha256_roundtrip_ok"] = False
        return info

    # Fallback: host-pulled download + host-side SHA-256 + host-side `gcloud storage cp`
    stage_py = f"""
import hashlib, json, subprocess, time
from pathlib import Path
t0 = time.time()
tar_p = Path("/tmp/weakbsd_ckpt_{ckpt_idx:03d}.tar.zst")
tar_p.unlink(missing_ok=True)
build_dir = Path({proj_dir!r}) / ".lake/build/lib/lean"
subprocess.run(["tar", "-C", str(build_dir), "-I", "zstd -3 -T2", "-cf", str(tar_p), "."], check=True)
h = hashlib.sha256()
sz = 0
with tar_p.open("rb") as fh:
    for chunk in iter(lambda: fh.read(1024 * 1024), b""):
        h.update(chunk)
        sz += len(chunk)
print("CKPT_JSON:" + json.dumps({{"ok": True, "remote_path": str(tar_p), "bytes": sz, "sha256": h.hexdigest(), "dt_s": round(time.time() - t0, 1)}}))
"""
    rc, out, err = colab_exec_python(session, stage_py, slot=slot, timeout_s=420, owned_sessions=owned_sessions)
    staged: dict[str, Any] = {"ok": False, "error": f"stage_rc={rc} {err[-200:]}"}
    for ln in out.splitlines():
        if ln.startswith("CKPT_JSON:"):
            staged = json.loads(ln[len("CKPT_JSON:") :])
            break
    if not staged.get("ok"):
        return staged

    with tempfile.TemporaryDirectory(prefix="weakbsd_ckpt_") as td:
        local_tar = Path(td) / filename
        dl = subprocess.run(
            _bitflux_colab_cmd(slot) + ["download", "-s", session, staged["remote_path"], str(local_tar)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        if dl.returncode != 0 or not local_tar.is_file():
            return {"ok": False, "transport": sign_mode, "error": f"download_failed:{dl.stderr[-250:]}"}
        h = hashlib.sha256()
        with local_tar.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        local_sha = h.hexdigest()
        up = subprocess.run(
            ["gcloud", "storage", "cp", str(local_tar), f"gs://{clean_bucket}/{obj_path}"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        sha_ok = (local_sha == staged["sha256"]) and (up.returncode == 0)
        return {
            "ok": sha_ok,
            "transport": sign_mode,
            "zero_vm_secrets": True,
            "bytes": local_tar.stat().st_size,
            "sha256": local_sha,
            "object_path": obj_path,
            "sha256_roundtrip_ok": sha_ok,
            "err": up.stderr[-200:] if up.returncode != 0 else "",
        }


def restore_checkpoint_from_gcs(
    session: str,
    *,
    proj_dir: str,
    bucket: str,
    source_run_id: str,
    filename: str = "ckpt-001.tar.zst",
    expected_sha256: str = "",
    slot: str = DEFAULT_SLOT,
    sa_json: str = "",
    impersonate_sa: str = "",
    owned_sessions: Iterable[str] = (),
) -> dict[str, Any]:
    """Restore a GCS checkpoint into `.lake/build/lib/lean` with zero VM secrets.

    The archive is checked only against `expected_sha256`; without it `sha256_match` is None.
    """
    clean_bucket, obj_path = validate_gcs_checkpoint_object(bucket, source_run_id, filename)
    if expected_sha256 and len(expected_sha256.strip()) != 64:
        raise ValueError(f"expected_sha256 must be 64 hex chars, got {expected_sha256!r}")
    exp_sha = expected_sha256.strip().lower()

    get_url = ""
    sign_mode = "host_pull_restore"
    if sa_json:
        get_url = mint_gcs_v4_signed_url(
            sa_json=sa_json,
            bucket=clean_bucket,
            object_path=obj_path,
            method="GET",
            content_type="",
            expires_sec=900,
        )
        sign_mode = "gcs_v4_signed_url_node_crypto"
    elif impersonate_sa:
        get_url = mint_gcs_v4_signed_url_gcloud(
            bucket=clean_bucket,
            object_path=obj_path,
            impersonate_sa=impersonate_sa,
            method="GET",
            content_type="",
            expires_sec=900,
        )
        sign_mode = "gcs_v4_signed_url_gcloud_impersonate"

    if not get_url:
        raise WeakBSDReplayError(
            "GCS V4 Signed GET URL is required for zero-VM-secret checkpoint restore "
            "(pass --sa-op-doc or --impersonate-sa)"
        )

    restore_py = f"""
import hashlib, json, subprocess, time
from pathlib import Path

t0 = time.time()
tar_p = Path("/tmp/weakbsd_restore.tar.zst")
tar_p.unlink(missing_ok=True)
r = subprocess.run(
    ["curl", "-sS", "-f", "-L", "-o", str(tar_p), {get_url!r}],
    capture_output=True, text=True, timeout=600,
)
if r.returncode != 0 or not tar_p.is_file():
    print("RESTORE_JSON:" + json.dumps({{"ok": False, "error": f"curl_rc={{r.returncode}}: {{r.stderr[-250:]}}"}}))
    raise SystemExit(0)

h = hashlib.sha256()
sz = 0
with tar_p.open("rb") as fh:
    for chunk in iter(lambda: fh.read(1024 * 1024), b""):
        h.update(chunk)
        sz += len(chunk)
got_sha = h.hexdigest()
exp_sha = {exp_sha!r}
if exp_sha and got_sha != exp_sha:
    tar_p.unlink(missing_ok=True)
    print("RESTORE_JSON:" + json.dumps({{"ok": False, "error": f"sha256_mismatch:{{got_sha}}!={{exp_sha}}", "bytes": sz, "sha256": got_sha}}))
    raise SystemExit(0)

build_dir = Path({proj_dir!r}) / ".lake/build/lib/lean"
build_dir.mkdir(parents=True, exist_ok=True)
ex = subprocess.run(
    ["tar", "-C", str(build_dir), "-I", "zstd -d -T2", "-xf", str(tar_p)],
    capture_output=True, text=True, timeout=600,
)
tar_p.unlink(missing_ok=True)
restored_oleans = sum(1 for _ in build_dir.rglob("*.olean"))
print("RESTORE_JSON:" + json.dumps({{
    "ok": ex.returncode == 0 and restored_oleans > 0,
    "bytes": sz,
    "sha256": got_sha,
    "sha256_match": (got_sha == exp_sha) if exp_sha else None,
    "restored_oleans": restored_oleans,
    "dt_s": round(time.time() - t0, 1),
    "err": ex.stderr[-250:] if ex.returncode != 0 else "",
}}))
"""
    rc, out, err = colab_exec_python(
        session,
        restore_py,
        slot=slot,
        timeout_s=720,
        owned_sessions=owned_sessions,
    )
    info: dict[str, Any] = {"ok": False, "error": f"exec_rc={rc} {err[-250:]}"}
    for ln in out.splitlines():
        if ln.startswith("RESTORE_JSON:"):
            info = json.loads(ln[len("RESTORE_JSON:") :])
            break
    info["transport"] = sign_mode
    info["zero_vm_secrets"] = True
    info["object_path"] = obj_path
    if not info.get("ok"):
        raise WeakBSDReplayError(f"Checkpoint restore failed for gs://{clean_bucket}/{obj_path}: {info}")
    return info


def count_target_cone_modules(
    session: str,
    *,
    proj_dir: str,
    targets: Sequence[str] = FULL_REPLAY_TARGETS,
    slot: str = DEFAULT_SLOT,
    owned_sessions: Iterable[str] = (),
) -> dict[str, Any]:
    """Count exact transitive local (`OAI.*` / `ComparatorChallenges.*`) modules in `targets`."""
    cone_py = f"""
import json, re
from pathlib import Path

root = Path({proj_dir!r})
imp_rx = re.compile(r"(?m)^(?:(?:public|private)\\s+)?(?:meta\\s+)?import\\s+(?:all\\s+)?((?:OAI|ComparatorChallenges)\\.[A-Za-z0-9_.]+)")
seen = set()
stack = list({list(targets)!r})
while stack:
    m = stack.pop()
    if m in seen:
        continue
    p = root / (m.replace(".", "/") + ".lean")
    if not p.is_file():
        continue
    seen.add(m)
    txt = p.read_text(encoding="utf-8", errors="replace")
    for dep in imp_rx.findall(txt):
        if dep not in seen:
            stack.append(dep)
oai_build = root / ".lake/build/lib/lean"
built_in_cone = sum(1 for m in seen if (oai_build / (m.replace(".", "/") + ".olean")).is_file())
print("CONE_JSON:" + json.dumps({{"cone_total": len(seen), "built_in_cone": built_in_cone}}))
"""
    rc, out, err = colab_exec_python(
        session,
        cone_py,
        slot=slot,
        timeout_s=90,
        owned_sessions=owned_sessions,
    )
    if rc == 0:
        for ln in out.splitlines():
            if ln.startswith("CONE_JSON:"):
                return json.loads(ln[len("CONE_JSON:") :])
    return {"cone_total": EXPECTED_WEAKBSD_TOTAL_MODULES, "built_in_cone": 0, "warn": (err or out)[-200:]}


def launch_detached_full_replay(
    session: str,
    *,
    proj_dir: str,
    run_id: str,
    slot: str = DEFAULT_SLOT,
    targets: Sequence[str] = FULL_REPLAY_TARGETS,
    jobs: int = DEFAULT_JOBS,
    owned_sessions: Iterable[str] = (),
    run_axiom_audit: bool = True,
) -> dict[str, Any]:
    """Launch detached `nohup` full `WeakBSD` replay + K2 watchdog inside the Colab VM."""
    script = render_detached_full_replay_script(
        proj_dir=proj_dir,
        run_id=run_id,
        targets=targets,
        jobs=jobs,
        run_axiom_audit=run_axiom_audit,
    )
    script_b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    log_p = f"/tmp/weakbsd_{run_id}.log"
    rc_p = f"/tmp/weakbsd_{run_id}.rc"
    pid_p = f"/tmp/weakbsd_{run_id}.pid"
    status_p = f"/tmp/weakbsd_{run_id}.status"
    sh_p = f"/tmp/run_weakbsd_{run_id}.sh"

    launcher_py = f"""
import base64, json, os, subprocess
from pathlib import Path

for p in ({log_p!r}, {rc_p!r}, {pid_p!r}, {status_p!r}):
    try:
        os.remove(p)
    except FileNotFoundError:
        pass

sh_path = Path({sh_p!r})
sh_path.write_bytes(base64.b64decode({script_b64!r}))
os.chmod(sh_path, 0o755)
with open({log_p!r}, "wb") as lf:
    proc = subprocess.Popen(
        ["nohup", "/bin/bash", str(sh_path)],
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
Path({pid_p!r}).write_text(str(proc.pid), encoding="utf-8")
print("LAUNCH_JSON:" + json.dumps({{"pid": proc.pid, "script": str(sh_path), "log": {log_p!r}}}))
"""
    rc, out, err = colab_exec_python(
        session,
        launcher_py,
        slot=slot,
        timeout_s=90,
        owned_sessions=owned_sessions,
    )
    if rc != 0:
        raise WeakBSDReplayError(f"Detached full launch failed rc={rc}: {(err or out)[-500:]}")
    for ln in out.splitlines():
        if ln.startswith("LAUNCH_JSON:"):
            return json.loads(ln[len("LAUNCH_JSON:") :])
    raise WeakBSDReplayError(f"Missing LAUNCH_JSON from detached launcher: {out[-400:]}")


# ---------------------------------------------------------------------------
# 8. Gate G2-1 Canary Runner & CLI
# ---------------------------------------------------------------------------
def run_g2_1_canary(
    *,
    session: str = DEFAULT_SESSION_NAME,
    slot: str = DEFAULT_SLOT,
    run_id: str = "",
    gcs_bucket: str = "",
    jobs: int = DEFAULT_JOBS,
    targets: Sequence[str] = CANARY_REQUIRED_TARGETS,
    receipt_path: Path | None = None,
    keep_vm_on_pass: bool = False,
    sa_op_doc: str = "",
    impersonate_sa: str = "",
    engine_op_item: str = "PhysProof Engine Ingest Token",
    timebox_minutes: float = G2_1_TIMEBOX_MINUTES,
    min_modules: int = G2_1_MIN_MODULES,
    skip_provision: bool = False,
) -> dict[str, Any]:
    """Execute `CNL-20261220-BEA0` Gate `G2-1` (30-min `TPU v5e-1` canary) end-to-end."""
    rid = run_id or f"g21-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    bucket = (gcs_bucket or os.environ.get("WEAKBSD_GCS_BUCKET") or "").strip()
    if not bucket:
        raise ValueError("gcs_bucket (or WEAKBSD_GCS_BUCKET env) is required for Gate G2-1")

    pre_existing = list_slot_sessions(slot)
    owned = (session,)
    sa_json = resolve_gcs_sa_json_from_host(op_doc_title=sa_op_doc)
    engine_tok = resolve_engine_ingest_token(op_item_title=engine_op_item)

    t0 = time.time()
    machine = weakbsd_machine(session, slot)

    receipt: dict[str, Any] = {
        "schema": SCHEMA_CANARY_RECEIPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "council_id": "CNL-20261220-BEA0",
        "gate": "G2-1",
        "run_id": rid,
        "slot": slot,
        "session": session,
        "hardware_requested": REQUIRED_TPU_VARIANT,
        "cu_per_hr": TPU_V5E1_CU_PER_HR,
        "jobs": jobs,
        "openai_math_sha": OPENAI_MATH_PINNED_SHA,
        "targets": list(targets),
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "pre_existing_sessions_preserved": list(pre_existing),
        "peak_rss_gib": 0.0,
        "peak_lean_vma": 0,
        "built_modules": 0,
        "zero_vm_secrets_verified": True,
        "engine_room_heartbeats": [],
    }

    should_stop = True
    try:
        if skip_provision:
            machine.adopt()
        else:
            provision_tpu_v5e1_session(machine, pre_existing_sessions=pre_existing)
        setup = setup_weakbsd_vm(session, slot=slot, jobs=jobs, owned_sessions=owned)
        receipt["setup"] = setup
        proj_dir = setup["proj_dir"]
        ram_gib = float(setup["ram_gib"])

        hb_start = report_progress(
            build_engine_rollup_payload(
                run_id=rid,
                phase="g2-1-canary",
                built_modules=0,
                total_modules=EXPECTED_WEAKBSD_TOTAL_MODULES,
                rss_gib=0.0,
                ram_gib=ram_gib,
                max_lean_vma=0,
                elapsed_s=time.time() - t0,
                est_cu=((time.time() - t0) / 3600.0) * TPU_V5E1_CU_PER_HR,
                note=f"Provisioned {slot.upper()} TPU {REQUIRED_TPU_VARIANT} ({setup['cpus']} vCPU, {ram_gib} GiB); starting -j {jobs} Wick/Fermion/RADCOM canary",
                active=True,
            ),
            token=engine_tok,
        )
        receipt["engine_room_heartbeats"].append({"stage": "start", "ok": hb_start.get("ok"), "http_status": hb_start.get("http_status")})

        # Launch canary build detached inside VM so we can poll RSS, VMAs & K2 every 20s.
        build_t0 = time.time()
        launch_info = launch_detached_full_replay(
            session,
            proj_dir=proj_dir,
            run_id=rid,
            slot=slot,
            targets=targets,
            jobs=jobs,
            owned_sessions=owned,
            run_axiom_audit=False,
        )
        receipt["launch"] = launch_info

        last_hb_modules = 0
        final_rc: int | None = None
        radcom_failed = False
        last_status: dict[str, Any] = {}
        max_sec = timebox_minutes * 60.0

        while True:
            time.sleep(20)
            build_elapsed = time.time() - build_t0
            total_elapsed = time.time() - t0
            est_cu = (total_elapsed / 3600.0) * TPU_V5E1_CU_PER_HR
            st = poll_vm_status(session, proj_dir=proj_dir, run_id=rid, slot=slot, owned_sessions=owned)
            if "error" in st:
                print(f"[g2-1 poll warn] {st['error']}", flush=True)
                if build_elapsed >= max_sec:
                    break
                continue
            last_status = st
            rss = float(st.get("used_gib", 0.0))
            vma = int(st.get("max_lean_vma", 0))
            built = int(st.get("built_oleans", 0))
            radcom_failed = radcom_failed or bool(st.get("radcom_precompile_failed", False))

            receipt["peak_rss_gib"] = max(receipt["peak_rss_gib"], rss)
            receipt["peak_lean_vma"] = max(receipt["peak_lean_vma"], vma)
            receipt["built_modules"] = max(receipt["built_modules"], built)

            print(
                f"[G2-1 {build_elapsed/60:.1f}m | {est_cu:.3f} CU] oleans={built} "
                f"rss={rss:.2f}/{ram_gib}GiB vma={vma} procs={st.get('lean_procs')} job={st.get('last_job')}",
                flush=True,
            )

            if built - last_hb_modules >= CANARY_ROLLUP_MODULE_STRIDE:
                last_hb_modules = built
                hb = report_progress(
                    build_engine_rollup_payload(
                        run_id=rid,
                        phase="g2-1-canary",
                        built_modules=built,
                        total_modules=EXPECTED_WEAKBSD_TOTAL_MODULES,
                        rss_gib=rss,
                        ram_gib=ram_gib,
                        max_lean_vma=vma,
                        elapsed_s=build_elapsed,
                        est_cu=est_cu,
                        last_job=str(st.get("last_job") or ""),
                        active=True,
                    ),
                    token=engine_tok,
                )
                receipt["engine_room_heartbeats"].append({"stage": f"mod_{built}", "ok": hb.get("ok"), "http_status": hb.get("http_status")})

            # Immediate K2 kill check during canary
            eta = project_replay_eta(
                built_modules=built,
                elapsed_s=build_elapsed,
                cu_per_hr=TPU_V5E1_CU_PER_HR,
            ) if built >= 200 else {"projected_total_hours": 0.0, "projected_total_cu": 0.0}
            k2_live = evaluate_k2_kill_switch(
                K2Metrics(
                    peak_rss_gib=receipt["peak_rss_gib"],
                    radcom_precompile_failed=radcom_failed,
                    elapsed_hours=total_elapsed / 3600.0,
                    projected_total_hours=eta.get("projected_total_hours", 0.0) if built >= 400 else 0.0,
                    est_cu=est_cu,
                    projected_total_cu=eta.get("projected_total_cu", 0.0) if built >= 400 else 0.0,
                )
            )
            if k2_live["triggered"]:
                receipt["k2_abort_live"] = k2_live
                colab_exec_python(
                    session,
                    "import subprocess; subprocess.run(['pkill','-9','-x','lake'], check=False); subprocess.run(['pkill','-9','-x','lean'], check=False)",
                    slot=slot,
                    timeout_s=30,
                    owned_sessions=owned,
                )
                final_rc = 137
                break

            if st.get("rc") is not None:
                final_rc = int(st["rc"])
                break

            if build_elapsed >= max_sec:
                # Timeboxed cleanly — stop build before checkpoint test
                colab_exec_python(
                    session,
                    "import subprocess; subprocess.run(['pkill','-9','-x','lake'], check=False); subprocess.run(['pkill','-9','-x','lean'], check=False)",
                    slot=slot,
                    timeout_s=30,
                    owned_sessions=owned,
                )
                final_rc = 124
                break

        build_elapsed = time.time() - build_t0
        eta_final = project_replay_eta(
            built_modules=receipt["built_modules"],
            elapsed_s=build_elapsed,
            cu_per_hr=TPU_V5E1_CU_PER_HR,
        )
        receipt["build_rc"] = final_rc
        receipt["build_elapsed_s"] = round(build_elapsed, 1)
        receipt["throughput"] = eta_final
        receipt["radcom_precompile_failed"] = radcom_failed
        receipt["last_job"] = last_status.get("last_job", "")
        receipt["build_log_tail"] = str(last_status.get("tail_excerpt") or "")[-1200:]

        # Checkpoint SHA-256 roundtrip test (zero VM secrets!)
        ckpt = upload_and_verify_checkpoint(
            session,
            proj_dir=proj_dir,
            bucket=bucket,
            run_id=rid,
            ckpt_idx=1,
            slot=slot,
            sa_json=sa_json,
            impersonate_sa=impersonate_sa,
            full_sha256_roundtrip=True,
            owned_sessions=owned,
        )
        receipt["checkpoint"] = ckpt

        gate_eval = evaluate_g2_1_canary_gate(
            build_rc=final_rc if final_rc is not None else -1,
            built_modules=int(receipt["built_modules"]),
            peak_rss_gib=float(receipt["peak_rss_gib"]),
            peak_lean_vma=int(receipt["peak_lean_vma"]),
            radcom_scoping_ok=bool(setup["radcom_audit"]["ok"]),
            radcom_precompile_failed=radcom_failed,
            checkpoint_sha256_verified=bool(ckpt.get("sha256_roundtrip_ok")),
            zero_vm_secrets_verified=True,
            engine_room_heartbeat_ok=any(h.get("ok") for h in receipt["engine_room_heartbeats"]),
            projected_total_hours=float(eta_final["projected_total_hours"]),
            projected_total_cu=float(eta_final["projected_total_cu"]),
            min_modules=min_modules,
        )
        receipt["net_gcp_usd"] = None  # not measured
        receipt["gate_evaluation"] = gate_eval
        receipt["status"] = gate_eval["status"]
        receipt["total_elapsed_s"] = round(time.time() - t0, 1)
        receipt["est_cu"] = round((receipt["total_elapsed_s"] / 3600.0) * TPU_V5E1_CU_PER_HR, 3)
        receipt["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()

        hb_end = report_progress(
            build_engine_rollup_payload(
                run_id=rid,
                phase="g2-1-canary",
                built_modules=int(receipt["built_modules"]),
                total_modules=EXPECTED_WEAKBSD_TOTAL_MODULES,
                rss_gib=float(receipt["peak_rss_gib"]),
                ram_gib=ram_gib,
                max_lean_vma=int(receipt["peak_lean_vma"]),
                elapsed_s=float(receipt["build_elapsed_s"]),
                est_cu=float(receipt["est_cu"]),
                note=f"Gate G2-1 {gate_eval['status']} ({eta_final['sec_per_module']:.3f}s/mod, proj {eta_final['projected_total_hours']:.2f}h/{eta_final['projected_total_cu']:.1f}CU, ckpt_sha256={ckpt.get('sha256_roundtrip_ok')})",
                kind="ok" if gate_eval["passed"] else "warn",
                active=bool(keep_vm_on_pass and gate_eval["passed"]),
            ),
            token=engine_tok,
        )
        receipt["engine_room_heartbeats"].append({"stage": "final", "ok": hb_end.get("ok"), "http_status": hb_end.get("http_status")})

        if keep_vm_on_pass and gate_eval["passed"]:
            should_stop = False

        if receipt_path is not None:
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        return receipt
    finally:
        if should_stop:
            stopped = machine.stop()
            receipt["teardown"] = {"ok": stopped.confirmed, "detail": stopped.detail}
            if receipt_path is not None:
                receipt_path.parent.mkdir(parents=True, exist_ok=True)
                receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            if not stopped.confirmed:
                raise MachineMayBeRunningError(machine.warning(stopped))


def uses_only_standard_axioms(axioms_txt: str, theorem_name: str = WEAKBSD_MAIN_THEOREM) -> bool:
    """Whether Lean's `#print axioms` answer names this theorem and no axiom beyond the standard three."""
    name = re.escape(f"'{theorem_name}'")
    lists = re.findall(rf"^{name} depends on axioms: \[([^\]]*)\]", axioms_txt, re.M)
    if not lists:
        return re.search(rf"^{name} does not depend on any axioms\s*$", axioms_txt, re.M) is not None
    return all({a.strip() for a in found.split(",")} <= EXPECTED_STANDARD_AXIOMS for found in lists)


def watch_detached_replay(
    *,
    session: str = DEFAULT_SESSION_NAME,
    slot: str = DEFAULT_SLOT,
    proj_dir: str = "/content/weakbsd/openai-math/lean",
    run_id: str,
    gcs_bucket: str,
    receipt_path: Path,
    sa_op_doc: str = "",
    impersonate_sa: str = "",
    engine_op_item: str = "PhysProof Engine Ingest Token",
    poll_interval_s: int = 60,
    ckpt_interval_s: int = CHECKPOINT_INTERVAL_SECONDS,
    rollup_interval_s: int = 180,
    rollup_module_stride: int = 250,
    initial_built: int = 0,
    total_modules: int = EXPECTED_WEAKBSD_TOTAL_MODULES,
    machine: PaidSession | None = None,
    sa_json: str | None = None,
    engine_tok: str | None = None,
) -> int:
    """Host-side 0-LLM-token detached watcher: periodic V4 ckpts + live engine rollups + K2 kill & teardown.

    `resume_full_replay` passes its machine and the secrets it already has, so that a second lookup
    cannot fail while the machine runs.
    """
    owned = (session,)
    if machine is None:
        sa_json = resolve_gcs_sa_json_from_host(op_doc_title=sa_op_doc)
        engine_tok = resolve_engine_ingest_token(op_item_title=engine_op_item)
        machine = weakbsd_machine(session, slot)
        machine.adopt()
    t0 = time.time()
    last_ckpt_ts = t0
    last_rollup_ts = 0.0
    last_rollup_mods = initial_built - rollup_module_stride
    ckpt_idx = 0
    peak_rss = 0.0
    peak_vma = 0
    checkpoints: list[dict[str, Any]] = []
    status_out = "RUNNING"
    final_rc: int | None = None
    last_st: dict[str, Any] = {}
    eff_total = max(1, int(total_modules or EXPECTED_WEAKBSD_TOTAL_MODULES))
    poll_errors = 0

    def _checkpoint(idx: int) -> dict[str, Any]:
        """A failed upload is recorded; it must not end the run."""
        try:
            return upload_and_verify_checkpoint(
                session,
                proj_dir=proj_dir,
                bucket=gcs_bucket,
                run_id=run_id,
                ckpt_idx=idx,
                slot=slot,
                sa_json=sa_json,
                impersonate_sa=impersonate_sa,
                full_sha256_roundtrip=False,
                owned_sessions=owned,
            )
        except Exception as exc:
            print(f"[watch checkpoint warn] {exc}", flush=True)
            return {"ok": False, "error": type(exc).__name__}

    try:
        while True:
            time.sleep(poll_interval_s)
            elapsed_s = time.time() - t0
            est_cu = (elapsed_s / 3600.0) * TPU_V5E1_CU_PER_HR
            st = poll_vm_status(session, proj_dir=proj_dir, run_id=run_id, slot=slot, owned_sessions=owned)
            if "error" in st:
                print(f"[watch poll warn] {st['error']}", flush=True)
                poll_errors += 1
                k2 = evaluate_k2_kill_switch(
                    K2Metrics(peak_rss_gib=peak_rss, elapsed_hours=elapsed_s / 3600.0, est_cu=est_cu)
                )
                if k2["triggered"]:
                    status_out = f"ABORTED_K2:{','.join(k2['reasons'])}"
                elif poll_errors >= MAX_CONSECUTIVE_POLL_ERRORS:
                    status_out = f"ABORTED_{poll_errors}_POLLS_FAILED"
                else:
                    continue
                final_rc = 137
                break
            poll_errors = 0
            last_st = st
            rss = float(st.get("used_gib", 0.0))
            ram_gib = float(st.get("ram_gib", TPU_V5E1_RAM_GIB))
            vma = int(st.get("max_lean_vma", 0))
            built = int(st.get("built_oleans", 0))
            delta_built = max(0, built - initial_built)
            peak_rss = max(peak_rss, rss)
            peak_vma = max(peak_vma, vma)
            eta = project_replay_eta(
                built_modules=built,
                total_modules=eff_total,
                elapsed_s=elapsed_s,
                cu_per_hr=TPU_V5E1_CU_PER_HR,
                initial_built=initial_built,
            )

            print(
                f"[WATCH {elapsed_s/60:.1f}m | {est_cu:.2f} CU] oleans={built}/{eff_total} (+{delta_built}) "
                f"rss={rss:.2f}/{ram_gib}GiB vma={vma} procs={st.get('lean_procs')} "
                f"eta={eta['projected_remaining_hours']:.2f}h job={st.get('last_job')}",
                flush=True,
            )

            now_ts = time.time()
            if (built - last_rollup_mods >= rollup_module_stride) or (now_ts - last_rollup_ts >= rollup_interval_s):
                last_rollup_mods = built
                last_rollup_ts = now_ts
                eta_note = f"+{delta_built} new · ETA {eta['projected_remaining_hours']:.2f}h" if delta_built > 0 else "verifying restored cache"
                report_progress(
                    build_engine_rollup_payload(
                        run_id=run_id,
                        phase="full",
                        built_modules=built,
                        total_modules=eff_total,
                        rss_gib=rss,
                        ram_gib=ram_gib,
                        max_lean_vma=vma,
                        elapsed_s=elapsed_s,
                        est_cu=est_cu,
                        last_job=str(st.get("last_job") or ""),
                        note=eta_note,
                        active=True,
                    ),
                    token=engine_tok,
                )

            k2 = evaluate_k2_kill_switch(
                K2Metrics(
                    peak_rss_gib=peak_rss,
                    radcom_precompile_failed=bool(st.get("radcom_precompile_failed", False)),
                    elapsed_hours=elapsed_s / 3600.0,
                    projected_total_hours=eta["projected_total_hours"] if delta_built >= 300 and elapsed_s >= 900 else 0.0,
                    est_cu=est_cu,
                    projected_total_cu=eta["projected_total_cu"] if delta_built >= 300 and elapsed_s >= 900 else 0.0,
                )
            )
            if k2["triggered"]:
                status_out = f"ABORTED_K2:{','.join(k2['reasons'])}"
                colab_exec_python(
                    session,
                    "import subprocess; subprocess.run(['pkill','-9','-x','lake'], check=False); subprocess.run(['pkill','-9','-x','lean'], check=False)",
                    slot=slot,
                    timeout_s=30,
                    owned_sessions=owned,
                )
                final_rc = 137
                break

            if st.get("rc") is not None:
                final_rc = int(st["rc"])
                status_out = str(st.get("status") or ("PASSED" if final_rc == 0 else f"FAILED_RC_{final_rc}"))
                if final_rc == 0 and not uses_only_standard_axioms(str(st.get("axioms_excerpt") or "")):
                    status_out = "AXIOM_AUDIT_FAILED"
                    final_rc = 1
                break

            if time.time() - last_ckpt_ts >= ckpt_interval_s and built > initial_built:
                ckpt_idx += 1
                ck = _checkpoint(ckpt_idx)
                checkpoints.append(ck)
                last_ckpt_ts = time.time()
                report_progress(
                    build_engine_rollup_payload(
                        run_id=run_id,
                        phase="full",
                        built_modules=built,
                        total_modules=eff_total,
                        rss_gib=rss,
                        ram_gib=ram_gib,
                        max_lean_vma=vma,
                        elapsed_s=elapsed_s,
                        est_cu=est_cu,
                        note=f"Checkpoint #{ckpt_idx} ok={ck.get('ok')} bytes={ck.get('bytes')} sha={str(ck.get('sha256') or '')[:12]}",
                        kind="ok" if ck.get("ok") else "warn",
                        active=True,
                    ),
                    token=engine_tok,
                )

        # Final checkpoint (if progress was made) + receipt + engine closeout
        final_built = int(last_st.get("built_oleans", initial_built))
        if final_built > initial_built:
            ckpt_idx += 1
            checkpoints.append(_checkpoint(ckpt_idx))
        elapsed_s = time.time() - t0
        est_cu = round((elapsed_s / 3600.0) * TPU_V5E1_CU_PER_HR, 3)

        rec = {
            "schema": SCHEMA_REPLAY_RECEIPT,
            "kernel_authority": KERNEL_AUTHORITY,
            "council_id": "CNL-20261220-BEA0",
            "run_id": run_id,
            "slot": slot,
            "session": session,
            "status": status_out,
            "build_rc": final_rc,
            "initial_built_modules": initial_built,
            "built_modules": final_built,
            "total_modules": eff_total,
            "peak_rss_gib": peak_rss,
            "peak_lean_vma": peak_vma,
            "elapsed_s": round(elapsed_s, 1),
            "est_cu": est_cu,
            "axioms_excerpt": last_st.get("axioms_excerpt", ""),
            "build_log_tail": last_st.get("tail_excerpt", ""),
            "checkpoints": checkpoints,
            "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")

        report_progress(
            build_engine_rollup_payload(
                run_id=run_id,
                phase="full",
                built_modules=final_built,
                total_modules=eff_total,
                rss_gib=peak_rss,
                ram_gib=float(last_st.get("ram_gib", TPU_V5E1_RAM_GIB)),
                max_lean_vma=peak_vma,
                elapsed_s=elapsed_s,
                est_cu=est_cu,
                note=f"Final status={status_out} rc={final_rc} ckpts={len(checkpoints)}",
                kind="ok" if final_rc == 0 else "warn",
                active=False,
            ),
            token=engine_tok,
        )
        return 0 if final_rc == 0 else 1
    finally:
        stopped = machine.stop()
        if receipt_path.is_file():
            rec = json.loads(receipt_path.read_text(encoding="utf-8"))
            rec["teardown"] = {"ok": stopped.confirmed, "detail": stopped.detail}
            receipt_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        if not stopped.confirmed:
            raise MachineMayBeRunningError(machine.warning(stopped))


def resume_full_replay(
    *,
    session: str = DEFAULT_SESSION_NAME,
    slot: str = DEFAULT_SLOT,
    run_id: str,
    gcs_bucket: str,
    resume_run_id: str,
    resume_ckpt: str = "ckpt-001.tar.zst",
    resume_sha256: str = "",
    jobs: int = 10,
    targets: Sequence[str] = FULL_REPLAY_TARGETS,
    receipt_path: Path,
    sa_op_doc: str = "",
    impersonate_sa: str = "",
    engine_op_item: str = "PhysProof Engine Ingest Token",
    poll_interval_s: int = 60,
    ckpt_interval_s: int = 1800,
    rollup_interval_s: int = 180,
) -> int:
    """Provision TPU v5e-1, bootstrap VM, restore GCS checkpoint (zero VM secrets), and run full replay."""
    pre_existing = list_slot_sessions(slot)
    owned = (session,)
    sa_json = resolve_gcs_sa_json_from_host(op_doc_title=sa_op_doc)
    engine_tok = resolve_engine_ingest_token(op_item_title=engine_op_item)

    machine = weakbsd_machine(session, slot)
    try:
        prov_out = provision_tpu_v5e1_session(machine, pre_existing_sessions=pre_existing)
        print(f"[resume-full] Provisioned {slot.upper()} {session}: {prov_out[:200]}", flush=True)

        setup = setup_weakbsd_vm(session, slot=slot, jobs=jobs, owned_sessions=owned)
        proj_dir = setup["proj_dir"]
        ram_gib = float(setup["ram_gib"])
        print(
            f"[resume-full] VM ready: {setup['cpus']} vCPU, {ram_gib} GiB, "
            f"mathlib_oleans={setup['mathlib_oleans']}, setup={setup['setup_dt_s']}s",
            flush=True,
        )

        restore = restore_checkpoint_from_gcs(
            session,
            proj_dir=proj_dir,
            bucket=gcs_bucket,
            source_run_id=resume_run_id,
            filename=resume_ckpt,
            expected_sha256=resume_sha256,
            slot=slot,
            sa_json=sa_json,
            impersonate_sa=impersonate_sa,
            owned_sessions=owned,
        )
        initial_built = int(restore["restored_oleans"])
        print(
            f"[resume-full] Restored {initial_built} .oleans ({restore['bytes']} B, "
            f"sha256_match={restore['sha256_match']}) in {restore['dt_s']}s",
            flush=True,
        )
        if restore["sha256_match"] is None:
            print("[resume-full] The restored archive was not checked: no --resume-sha256 was given.", flush=True)

        cone = count_target_cone_modules(
            session,
            proj_dir=proj_dir,
            targets=targets,
            slot=slot,
            owned_sessions=owned,
        )
        cone_total = int(cone.get("cone_total") or EXPECTED_WEAKBSD_TOTAL_MODULES)
        print(
            f"[resume-full] Target cone size: {cone_total} local modules "
            f"({cone.get('built_in_cone', 0)} already present in cone; {initial_built} total .oleans)",
            flush=True,
        )

        report_progress(
            build_engine_rollup_payload(
                run_id=run_id,
                phase="resume",
                built_modules=initial_built,
                total_modules=cone_total,
                rss_gib=0.0,
                ram_gib=ram_gib,
                max_lean_vma=0,
                elapsed_s=float(setup["setup_dt_s"]) + float(restore["dt_s"]),
                est_cu=((float(setup["setup_dt_s"]) + float(restore["dt_s"])) / 3600.0) * TPU_V5E1_CU_PER_HR,
                note=f"Resumed -j {jobs} from {resume_run_id}/{resume_ckpt} ({initial_built}/{cone_total} .oleans, ckpt every {ckpt_interval_s//60}m)",
                active=True,
            ),
            token=engine_tok,
        )

        launch = launch_detached_full_replay(
            session,
            proj_dir=proj_dir,
            run_id=run_id,
            slot=slot,
            targets=targets,
            jobs=jobs,
            owned_sessions=owned,
            run_axiom_audit=True,
        )
        print(f"[resume-full] Detached build launched: {json.dumps(launch)}", flush=True)

        return watch_detached_replay(
            session=session,
            slot=slot,
            proj_dir=proj_dir,
            run_id=run_id,
            gcs_bucket=gcs_bucket,
            receipt_path=receipt_path,
            impersonate_sa=impersonate_sa,
            poll_interval_s=poll_interval_s,
            ckpt_interval_s=ckpt_interval_s,
            rollup_interval_s=rollup_interval_s,
            initial_built=initial_built,
            total_modules=cone_total,
            machine=machine,
            sa_json=sa_json,
            engine_tok=engine_tok,
        )
    finally:
        machine.stop_or_raise()  # does nothing if the watcher already stopped it


# ---------------------------------------------------------------------------
# 8. Ephemeral Zero-SA GCE High-RAM (>=256 GiB) Stock `leanchecker --fresh`
# ---------------------------------------------------------------------------
def validate_gce_highmem_vm_name(vm_name: str) -> str:
    """Fail-closed validation ensuring GCE operations touch strictly `exp-weakbsd-*` VMs."""
    name = (vm_name or "").strip()
    if not SESSION_NAME_RE.match(name):
        raise ValueError(f"Invalid GCE VM name {vm_name!r}: must match {SESSION_NAME_RE.pattern}")
    if name in PROTECTED_SIBLING_SESSIONS or any(name.startswith(p) for p in PROTECTED_SIBLING_PREFIXES):
        raise SiblingSessionProtectionError(
            f"Refused GCE VM name {name!r}: collides with protected sibling session/prefix."
        )
    if not name.startswith(GCE_HIGHMEM_ALLOWED_VM_PREFIX):
        raise SiblingSessionProtectionError(
            f"Refused GCE VM name {name!r}: must start with {GCE_HIGHMEM_ALLOWED_VM_PREFIX!r}."
        )
    return name


def validate_gce_highmem_config(
    *,
    gcloud_config: str,
    vm_name: str,
    zone: str,
    machine_type: str = GCE_HIGHMEM_DEFAULT_MACHINE,
    boot_disk_gb: int = GCE_HIGHMEM_DEFAULT_BOOT_DISK_GB,
    max_run_duration_s: int = GCE_HIGHMEM_DEFAULT_MAX_RUN_DURATION_S,
    vm_max_map_count: int = GCE_HIGHMEM_MIN_VM_MAX_MAP_COUNT,
) -> dict[str, Any]:
    """Validate ephemeral zero-SA GCE High-RAM stock `leanchecker --fresh` parameters fail-closed."""
    cfg = (gcloud_config or "").strip()
    if not GCLOUD_CONFIG_RE.match(cfg):
        raise ValueError(f"Invalid gcloud_config {gcloud_config!r}")
    safe_vm = validate_gce_highmem_vm_name(vm_name)
    z = (zone or "").strip()
    if not GCE_ZONE_RE.match(z):
        raise ValueError(f"Invalid GCE zone {zone!r}")
    if machine_type not in GCE_HIGHMEM_ALLOWED_MACHINES:
        raise ValueError(
            f"Unsupported GCE highmem machine_type {machine_type!r}; allowed={GCE_HIGHMEM_ALLOWED_MACHINES}"
        )
    if not (GCE_HIGHMEM_MIN_BOOT_DISK_GB <= int(boot_disk_gb) <= GCE_HIGHMEM_MAX_BOOT_DISK_GB):
        raise ValueError(
            f"boot_disk_gb must be in [{GCE_HIGHMEM_MIN_BOOT_DISK_GB}, {GCE_HIGHMEM_MAX_BOOT_DISK_GB}], got {boot_disk_gb}"
        )
    if not (600 <= int(max_run_duration_s) <= GCE_HIGHMEM_HARD_MAX_RUN_DURATION_S):
        raise ValueError(
            f"max_run_duration_s must be in [600, {GCE_HIGHMEM_HARD_MAX_RUN_DURATION_S}], got {max_run_duration_s}"
        )
    if int(vm_max_map_count) < GCE_HIGHMEM_MIN_VM_MAX_MAP_COUNT:
        raise ValueError(
            f"vm_max_map_count must be >= {GCE_HIGHMEM_MIN_VM_MAX_MAP_COUNT} "
            f"(stock leanchecker --fresh maps ~130k native VMAs), got {vm_max_map_count}"
        )
    return {
        "gcloud_config": cfg,
        "vm_name": safe_vm,
        "zone": z,
        "machine_type": machine_type,
        "boot_disk_gb": int(boot_disk_gb),
        "max_run_duration_s": int(max_run_duration_s),
        "vm_max_map_count": int(vm_max_map_count),
    }


def build_gce_highmem_create_cmd(
    *,
    gcloud_config: str,
    vm_name: str,
    zone: str,
    machine_type: str = GCE_HIGHMEM_DEFAULT_MACHINE,
    boot_disk_gb: int = GCE_HIGHMEM_DEFAULT_BOOT_DISK_GB,
    max_run_duration_s: int = GCE_HIGHMEM_DEFAULT_MAX_RUN_DURATION_S,
    vm_max_map_count: int = GCE_HIGHMEM_MIN_VM_MAX_MAP_COUNT,
    min_cpu_platform: str | None = "Intel Ice Lake",
) -> list[str]:
    """Build fail-closed zero-SA, hypervisor-TTL `gcloud compute instances create` command."""
    v = validate_gce_highmem_config(
        gcloud_config=gcloud_config,
        vm_name=vm_name,
        zone=zone,
        machine_type=machine_type,
        boot_disk_gb=boot_disk_gb,
        max_run_duration_s=max_run_duration_s,
        vm_max_map_count=vm_max_map_count,
    )
    cmd = [
        "gcloud",
        f"--configuration={v['gcloud_config']}",
        "compute",
        "instances",
        "create",
        v["vm_name"],
        f"--zone={v['zone']}",
        f"--machine-type={v['machine_type']}",
        "--image-family=ubuntu-2404-lts-amd64",
        "--image-project=ubuntu-os-cloud",
        f"--boot-disk-size={v['boot_disk_gb']}GB",
        "--boot-disk-type=pd-ssd",
        "--boot-disk-auto-delete",
        "--no-service-account",
        "--no-scopes",
        f"--max-run-duration={v['max_run_duration_s']}s",
        "--instance-termination-action=DELETE",
        "--quiet",
    ]
    if min_cpu_platform:
        cmd.append(f"--min-cpu-platform={min_cpu_platform}")
    assert_no_vm_secrets_in_payload(" ".join(cmd))
    return cmd


def build_gce_highmem_delete_cmd(
    *,
    gcloud_config: str,
    vm_name: str,
    zone: str,
) -> list[str]:
    """Build fail-closed `gcloud compute instances delete` command locked strictly to `exp-weakbsd-*`."""
    cfg = (gcloud_config or "").strip()
    if not GCLOUD_CONFIG_RE.match(cfg):
        raise ValueError(f"Invalid gcloud_config {gcloud_config!r}")
    safe_vm = validate_gce_highmem_vm_name(vm_name)
    z = (zone or "").strip()
    if not GCE_ZONE_RE.match(z):
        raise ValueError(f"Invalid GCE zone {zone!r}")
    return [
        "gcloud",
        f"--configuration={cfg}",
        "compute",
        "instances",
        "delete",
        safe_vm,
        f"--zone={z}",
        "--quiet",
    ]


def render_module_mode_clay_audit_lean() -> str:
    """Return canonical Lean 4 module-mode `#print axioms` + Clay DefEq audit file."""
    return (
        "module\n\n"
        "public import OAI.NumberTheory.BSD.WeakBSD\n\n"
        f"#print axioms {WEAKBSD_MAIN_THEOREM}\n"
        f"#check @{WEAKBSD_MAIN_THEOREM}\n\n"
        "public section\n\n"
        "theorem weakBSD_matches_clay_statement :\n"
        "    ∀ (E : WeierstrassCurve.Affine ℚ) [E.IsElliptic],\n"
        "      ∃ L : ℂ → ℂ,\n"
        "        (Meromorphic L ∧ ∀ s : ℂ, (3 : ℝ) / 2 < s.re → L s = E.LSeries s) ∧\n"
        "        meromorphicOrderAt L 1 = Module.finrank ℤ E.Point :=\n"
        f"  fun E _ => {WEAKBSD_MAIN_THEOREM} E\n\n"
        "#print axioms weakBSD_matches_clay_statement\n\n"
        "end\n"
    )


def render_stock_leanchecker_fresh_script(
    *,
    proj_dir: str,
    target: str = "OAI.NumberTheory.BSD.WeakBSD",
    vm_max_map_count: int = GCE_HIGHMEM_MIN_VM_MAX_MAP_COUNT,
    rc_path: str = "/tmp/step_leanchecker_fresh.rc",
) -> str:
    """Render 100% stock `lake env leanchecker --fresh` bash script (zero `LD_PRELOAD`, zero `lake build`)."""
    if int(vm_max_map_count) < GCE_HIGHMEM_MIN_VM_MAX_MAP_COUNT:
        raise ValueError(
            f"vm_max_map_count must be >= {GCE_HIGHMEM_MIN_VM_MAX_MAP_COUNT}, got {vm_max_map_count}"
        )
    if not LEAN_MODULE_RE.match(target or ""):
        raise ValueError(f"Invalid Lean target module {target!r}")
    if not proj_dir or "\n" in proj_dir or '"' in proj_dir:
        raise ValueError(f"Invalid proj_dir {proj_dir!r}")
    if not rc_path or "\n" in rc_path or '"' in rc_path:
        raise ValueError(f"Invalid rc_path {rc_path!r}")

    script = f"""#!/usr/bin/env bash
set -uo pipefail
export PATH="$HOME/.elan/bin:$PATH"
CUR_MMAP="$(cat /proc/sys/vm/max_map_count)"
if [ "$CUR_MMAP" -lt {int(vm_max_map_count)} ]; then
  echo "ERROR: vm.max_map_count=$CUR_MMAP < {int(vm_max_map_count)}" >&2
  echo "99" > "{rc_path}"
  exit 99
fi
cd "{proj_dir}"
echo "=== leanchecker_fresh START $(date -u +%Y-%m-%dT%H:%M:%SZ) vm.max_map_count=$CUR_MMAP ==="
env -u LD_PRELOAD -u GLIBC_TUNABLES lake env leanchecker --fresh {target}
RC=$?
echo "=== leanchecker_fresh EXIT rc=$RC $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "$RC" > "{rc_path}"
exit "$RC"
"""
    assert_no_vm_secrets_in_payload(script)
    return script


def evaluate_gce_highmem_verdict(
    *,
    leanchecker_rc: int | None,
    axiom_defeq_rc: int | None,
    axiom_defeq_stdout: str,
    comparator_bsd_rc: int | None,
    weakbsd_src_rc: int | None,
) -> dict[str, Any]:
    """Evaluate canonical stock `leanchecker --fresh` + post-check verdict fail-closed."""
    ax_out = str(axiom_defeq_stdout or "")
    weak_ax_ok = (
        f"'{WEAKBSD_MAIN_THEOREM}' depends on axioms: [propext, Classical.choice, Quot.sound]" in ax_out
    )
    clay_ax_ok = (
        "'weakBSD_matches_clay_statement' depends on axioms: [propext, Classical.choice, Quot.sound]" in ax_out
    )
    forbidden_clean = (
        "sorryAx" not in ax_out
        and "ofReduceBool" not in ax_out
        and "trustCompiler" not in ax_out
    )
    checks = {
        "leanchecker_fresh_ok": leanchecker_rc == 0,
        "axiom_defeq_rc_ok": axiom_defeq_rc == 0,
        "weakbsd_axioms_standard_only": weak_ax_ok,
        "clay_defeq_axioms_standard_only": clay_ax_ok,
        "zero_forbidden_axioms": forbidden_clean,
        "comparator_bsd_elab_ok": comparator_bsd_rc == 0,
        "weakbsd_src_elab_ok": weakbsd_src_rc == 0,
    }
    passed = all(checks.values())
    status = (
        "KERNEL_REPLAYED_LEANCHECKER_FRESH_PASS"
        if passed
        else f"LEANCHECKER_RC_{leanchecker_rc}_AX{axiom_defeq_rc}_COMP{comparator_bsd_rc}_SRC{weakbsd_src_rc}"
    )
    return {"passed": passed, "status": status, "checks": checks}


def build_gce_highmem_verify_plan(
    *,
    run_id: str,
    gcloud_config: str,
    vm_name: str,
    zones: Sequence[str] = GCE_HIGHMEM_DEFAULT_ZONES,
    machine_type: str = GCE_HIGHMEM_DEFAULT_MACHINE,
    boot_disk_gb: int = GCE_HIGHMEM_DEFAULT_BOOT_DISK_GB,
    max_run_duration_s: int = GCE_HIGHMEM_DEFAULT_MAX_RUN_DURATION_S,
    vm_max_map_count: int = GCE_HIGHMEM_MIN_VM_MAX_MAP_COUNT,
    gcs_bucket: str,
    source_run_id: str,
    source_ckpt: str,
    expected_sha256: str,
    target: str = "OAI.NumberTheory.BSD.WeakBSD",
    max_rss_gib: float = GCE_HIGHMEM_DEFAULT_MAX_RSS_GIB,
    max_wall_s: int = GCE_HIGHMEM_DEFAULT_MAX_WALL_S,
    min_cpu_platform: str | None = "Intel Ice Lake",
) -> dict[str, Any]:
    """Build & validate a zero-PII plan for ephemeral zero-SA GCE High-RAM stock `leanchecker --fresh`."""
    if not RUN_ID_RE.match(run_id or ""):
        raise ValueError(f"Invalid run_id {run_id!r}")
    if not zones:
        raise ValueError("zones must be non-empty")
    sha_norm = (expected_sha256 or "").strip().lower()
    if not SHA256_HEX_RE.match(sha_norm):
        raise ValueError("expected_sha256 must be a 64-character lowercase hex SHA-256 digest")
    if float(max_rss_gib) <= 0 or float(max_rss_gib) > 512.0:
        raise ValueError(f"max_rss_gib out of range: {max_rss_gib}")
    if int(max_wall_s) <= 0 or int(max_wall_s) >= int(max_run_duration_s):
        raise ValueError(
            f"max_wall_s ({max_wall_s}) must be strictly inside hypervisor max_run_duration_s ({max_run_duration_s})"
        )
    safe_bucket, obj_path = validate_gcs_checkpoint_object(gcs_bucket, source_run_id, source_ckpt)
    for z in zones:
        validate_gce_highmem_config(
            gcloud_config=gcloud_config,
            vm_name=vm_name,
            zone=z,
            machine_type=machine_type,
            boot_disk_gb=boot_disk_gb,
            max_run_duration_s=max_run_duration_s,
            vm_max_map_count=vm_max_map_count,
        )
    first_zone = str(zones[0])
    create_cmd = build_gce_highmem_create_cmd(
        gcloud_config=gcloud_config,
        vm_name=vm_name,
        zone=first_zone,
        machine_type=machine_type,
        boot_disk_gb=boot_disk_gb,
        max_run_duration_s=max_run_duration_s,
        vm_max_map_count=vm_max_map_count,
        min_cpu_platform=min_cpu_platform,
    )
    delete_cmd = build_gce_highmem_delete_cmd(
        gcloud_config=gcloud_config,
        vm_name=vm_name,
        zone=first_zone,
    )
    # Validate stock script generation fail-closed
    _ = render_stock_leanchecker_fresh_script(
        proj_dir="/var/tmp/weakbsd/openai-math/lean",
        target=target,
        vm_max_map_count=vm_max_map_count,
    )
    plan: dict[str, Any] = {
        "schema": SCHEMA_GCE_HIGHMEM_PLAN,
        "kernel_authority": KERNEL_AUTHORITY,
        "council_id": "CNL-20261220-BEA0",
        "run_id": run_id,
        "backend": "gce_highmem_ephemeral_zero_sa",
        "gcloud_config": gcloud_config,
        "vm_name": vm_name,
        "zones": list(zones),
        "machine_type": machine_type,
        "boot_disk_gb": int(boot_disk_gb),
        "vm_max_map_count": int(vm_max_map_count),
        "target": target,
        "pinned_sources": {
            "repo_url": OPENAI_MATH_REPO_URL,
            "commit_sha": OPENAI_MATH_PINNED_SHA,
            "mathlib_sha_prefix": UNPATCHED_MATHLIB_SHA_PREFIX,
            "toolchain": PINNED_LEAN_TOOLCHAIN,
            "expected_oleans": EXPECTED_WEAKBSD_FULL_OLEANS,
        },
        "checkpoint": {
            "bucket": safe_bucket,
            "object_path": obj_path,
            "expected_sha256": sha_norm,
            "transport": "host_minted_single_object_gcs_v4_signed_get_url",
        },
        "security": {
            "zero_vm_secrets": True,
            "no_service_account": True,
            "no_scopes": True,
            "no_ld_preload": True,
            "no_lake_build_after_restore": True,
            "hypervisor_max_run_duration_s": int(max_run_duration_s),
            "hypervisor_termination_action": "DELETE",
            "telemetry_room": ALLOWED_TELEMETRY_ROOM,
        },
        "guards": {
            "max_rss_gib": float(max_rss_gib),
            "max_wall_s": int(max_wall_s),
        },
        "create_cmd_preview": create_cmd,
        "delete_cmd_preview": delete_cmd,
    }
    assert_zero_pii(json.dumps(plan, ensure_ascii=False), context="weakbsd_gce_highmem_plan")
    return plan


def gce_highmem_usd_per_hour(machine_type: str) -> float:
    return int(machine_type.rsplit("-", 1)[1]) * GCE_HIGHMEM_USD_PER_VCPU_HOUR


def run_gce_highmem_leanchecker(
    *,
    run_id: str,
    gcloud_config: str,
    vm_name: str,
    gcs_bucket: str,
    source_run_id: str,
    source_ckpt: str,
    expected_sha256: str,
    receipt_path: Path,
    zones: Sequence[str] = GCE_HIGHMEM_DEFAULT_ZONES,
    machine_type: str = GCE_HIGHMEM_DEFAULT_MACHINE,
    boot_disk_gb: int = GCE_HIGHMEM_DEFAULT_BOOT_DISK_GB,
    max_run_duration_s: int = GCE_HIGHMEM_DEFAULT_MAX_RUN_DURATION_S,
    vm_max_map_count: int = GCE_HIGHMEM_MIN_VM_MAX_MAP_COUNT,
    target: str = "OAI.NumberTheory.BSD.WeakBSD",
    sa_op_doc: str = "",
    engine_op_item: str = "PhysProof Engine Ingest Token",
    max_rss_gib: float = GCE_HIGHMEM_DEFAULT_MAX_RSS_GIB,
    max_wall_s: int = GCE_HIGHMEM_DEFAULT_MAX_WALL_S,
    poll_interval_s: int = 60,
    rollup_interval_s: int = 180,
    min_cpu_platform: str | None = "Intel Ice Lake",
    est_gross_usd_per_hr: float | None = None,
    gcp_credit_usd: float = 0.0,
    expected_oleans: int = EXPECTED_WEAKBSD_FULL_OLEANS,
) -> int:
    """Provision an ephemeral zero-SA GCE High-RAM VM and verify stock `leanchecker --fresh` end-to-end."""
    plan = build_gce_highmem_verify_plan(
        run_id=run_id,
        gcloud_config=gcloud_config,
        vm_name=vm_name,
        zones=zones,
        machine_type=machine_type,
        boot_disk_gb=boot_disk_gb,
        max_run_duration_s=max_run_duration_s,
        vm_max_map_count=vm_max_map_count,
        gcs_bucket=gcs_bucket,
        source_run_id=source_run_id,
        source_ckpt=source_ckpt,
        expected_sha256=expected_sha256,
        target=target,
        max_rss_gib=max_rss_gib,
        max_wall_s=max_wall_s,
        min_cpu_platform=min_cpu_platform,
    )
    usd_per_hr = est_gross_usd_per_hr or gce_highmem_usd_per_hour(machine_type)
    # Checked for the longest possible run, because Google deletes the VM only after that time.
    worst_usd = max_run_duration_s / 3600.0 * usd_per_hr
    k2 = evaluate_k2_kill_switch(K2Metrics(net_gcp_usd=max(0.0, worst_usd - gcp_credit_usd)))
    if k2["triggered"]:
        raise WeakBSDReplayError(
            f"Not starting: {machine_type} for up to {max_run_duration_s}s can cost ${worst_usd:.2f}, and credit "
            f"covers ${gcp_credit_usd:.2f} of that ({k2['reasons'][0]}). Pass --gcp-credit-usd with the credit "
            "that is left on the account, or lower --max-run-duration-s."
        )
    sa_json = resolve_gcs_sa_json_from_host(op_doc_title=sa_op_doc)
    if not sa_json:
        raise WeakBSDReplayError(
            "Missing host GCS V4 signing service account JSON (set WEAKBSD_GCS_SA_JSON or pass --sa-op-doc)."
        )
    engine_tok = ""
    try:
        engine_tok = resolve_engine_ingest_token(op_item_title=engine_op_item)
    except WeakBSDReplayError:
        engine_tok = ""

    work_dir = "/var/tmp/weakbsd"
    proj_dir = f"{work_dir}/openai-math/lean"
    # Zone of a VM that exists or may exist. Set before `create`, which can be cut off half-way.
    vm_zone = ""

    def _save_receipt(rec: dict[str, Any]) -> None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")

    def _delete_vm(zone: str) -> StopOutcome:
        return delete_gce_vm(build_gce_highmem_delete_cmd(gcloud_config=gcloud_config, vm_name=vm_name, zone=zone))

    def _handle_sig(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sig)
    prev_sigint = signal.signal(signal.SIGINT, _handle_sig)

    def _ssh_run(vm: str, zone: str, cmd: str, *, timeout_s: int = 180) -> tuple[int, str, str]:
        ssh_cmd = [
            "gcloud",
            f"--configuration={gcloud_config}",
            "compute",
            "ssh",
            vm,
            f"--zone={zone}",
            "--quiet",
            "--ssh-flag=-o StrictHostKeyChecking=no",
            "--ssh-flag=-o UserKnownHostsFile=/dev/null",
            "--ssh-flag=-o BatchMode=yes",
            "--ssh-flag=-o ConnectTimeout=20",
            "--ssh-flag=-o ServerAliveInterval=30",
            f"--command={cmd}",
        ]
        try:
            p = subprocess.run(
                ssh_cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return 124, "", f"ssh gave no answer within {timeout_s}s"
        return p.returncode, p.stdout, p.stderr

    def _ssh_python(vm: str, zone: str, py_code: str, *, timeout_s: int = 180) -> tuple[int, str, str]:
        assert_no_vm_secrets_in_payload(py_code)
        b64 = base64.b64encode(py_code.encode("utf-8")).decode("ascii")
        return _ssh_run(
            vm,
            zone,
            f"python3 -c \"import base64; exec(base64.b64decode('{b64}').decode('utf-8'))\"",
            timeout_s=timeout_s,
        )

    t0 = time.time()
    receipt: dict[str, Any] = {
        "schema": SCHEMA_GCE_HIGHMEM_RECEIPT,
        "kernel_authority": KERNEL_AUTHORITY,
        "council_id": "CNL-20261220-BEA0",
        "run_id": run_id,
        "machine_type": machine_type,
        "vm_name": vm_name,
        "zero_vm_secrets": True,
        "no_service_account": True,
        "no_ld_preload": True,
        "target": target,
        "object_path": plan["checkpoint"]["object_path"],
        "expected_sha256": plan["checkpoint"]["expected_sha256"],
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "guards": plan["guards"],
        "rss_samples": [],
    }

    try:
        created_zone = ""
        create_errors: list[str] = []
        cpu_candidates: tuple[str | None, ...] = (min_cpu_platform, None) if min_cpu_platform else (None,)
        for z, cpu_plat in [(z, c) for z in zones for c in cpu_candidates]:
            cmd = build_gce_highmem_create_cmd(
                gcloud_config=gcloud_config,
                vm_name=vm_name,
                zone=z,
                machine_type=machine_type,
                boot_disk_gb=boot_disk_gb,
                max_run_duration_s=max_run_duration_s,
                vm_max_map_count=vm_max_map_count,
                min_cpu_platform=cpu_plat,
            )
            vm_zone = z
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180, check=False)
            if proc.returncode == 0:
                created_zone = z
                break
            error = (proc.stderr or proc.stdout).strip()
            create_errors.append(f"{z}/{cpu_plat}: {error[-200:]}")
            if "already exists" in error.lower():
                vm_zone = ""  # not ours to delete
                break
            # `create` can also fail after the VM was made, so make sure before trying elsewhere.
            if not _delete_vm(z).confirmed:
                break
            vm_zone = ""
        if not created_zone:
            raise WeakBSDReplayError("Failed to create ephemeral GCE highmem VM:\n  " + "\n  ".join(create_errors))
        receipt["zone"] = created_zone
        _save_receipt(receipt)

        ssh_t0 = time.time()
        while time.time() - ssh_t0 < 180:
            rc, out, _ = _ssh_run(vm_name, created_zone, "echo SSH_READY", timeout_s=30)
            if rc == 0 and "SSH_READY" in out:
                break
            time.sleep(5)
        else:
            raise WeakBSDReplayError("SSH did not become ready within 180s")

        hw_py = f"""
import json, os, platform, re, shutil, subprocess
from pathlib import Path
subprocess.run(["sudo", "sysctl", "-w", "vm.max_map_count={int(vm_max_map_count)}"], check=True, capture_output=True)
mem_kb = int(re.search(r"MemTotal:\\s+(\\d+)", Path("/proc/meminfo").read_text()).group(1))
du = shutil.disk_usage("/var/tmp")
print("HW_JSON:" + json.dumps({{
    "cpus": os.cpu_count() or 0,
    "ram_gib": round(mem_kb / (1024 * 1024), 2),
    "uname": platform.platform(),
    "disk_free_gib": round(du.free / (1024 ** 3), 2),
    "vm_max_map_count": int(Path("/proc/sys/vm/max_map_count").read_text().strip()),
}}))
"""
        hrc, hout, herr = _ssh_python(vm_name, created_zone, hw_py, timeout_s=60)
        hw_info = next((json.loads(ln[8:]) for ln in hout.splitlines() if ln.startswith("HW_JSON:")), None)
        if not hw_info:
            raise WeakBSDReplayError(f"Hardware probe failed rc={hrc}: {hout[-250:]} {herr[-250:]}")
        receipt["hardware_live"] = hw_info
        _save_receipt(receipt)
        ram_gib_live = float(hw_info["ram_gib"])
        model_label = f"GCE {machine_type} ({ram_gib_live:.0f} GiB Stock)"

        boot_py = f"""
import base64, json, os, shutil, subprocess, time
from pathlib import Path
t0 = time.time()
subprocess.run(["sudo", "apt-get", "update", "-qq"], check=True)
subprocess.run(["sudo", "apt-get", "install", "-y", "-qq", "git", "curl", "zstd", "ca-certificates", "tar", "xz-utils"], check=True)
env = os.environ.copy()
elan_bin = str(Path.home() / ".elan" / "bin")
env["PATH"] = elan_bin + ":" + env.get("PATH", "")
if not (Path.home() / ".elan/bin/elan").exists():
    subprocess.run(
        ["bash", "-lc", "curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none"],
        env=env,
        check=True,
    )
work = Path({work_dir!r})
repo = work / "openai-math"
proj_dir = repo / "lean"
if not (proj_dir / "lakefile.lean").exists():
    work.mkdir(parents=True, exist_ok=True)
    if repo.exists():
        shutil.rmtree(repo)
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", {OPENAI_MATH_REPO_URL!r}], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "core.sparseCheckout", "true"], check=True)
    subprocess.run(["git", "-C", str(repo), "sparse-checkout", "init", "--cone"], check=True)
    subprocess.run(["git", "-C", str(repo), "sparse-checkout", "set", "lean"], check=True)
    subprocess.run(["git", "-C", str(repo), "fetch", "--depth", "1", "origin", {OPENAI_MATH_PINNED_SHA!r}], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "FETCH_HEAD"], check=True)
head_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
tc = (proj_dir / "lean-toolchain").read_text(encoding="utf-8").strip()
lakefile_b64 = base64.b64encode((proj_dir / "lakefile.lean").read_bytes()).decode("ascii")
os.chdir(str(proj_dir))
r_upd = subprocess.run(["lake", "update"], env=env, capture_output=True, text=True)
r_cache = subprocess.run(["lake", "exe", "cache", "get"], env=env, capture_output=True, text=True)
mathlib_dir = proj_dir / ".lake/packages/mathlib"
mathlib_sha = subprocess.check_output(["git", "-C", str(mathlib_dir), "rev-parse", "HEAD"], text=True).strip()
mathlib_oleans = sum(1 for _ in (mathlib_dir / ".lake/build/lib/lean").rglob("*.olean"))
lean_ver = subprocess.run([elan_bin + "/lean", "--version"], cwd=str(proj_dir), env=env, capture_output=True, text=True).stdout.strip()
print("BOOT_JSON:" + json.dumps({{
    "proj_dir": str(proj_dir),
    "head_sha": head_sha,
    "git_dirty": subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip(),
    "toolchain": tc,
    "lean_version": lean_ver,
    "mathlib_sha": mathlib_sha,
    "mathlib_dirty": subprocess.check_output(["git", "-C", str(mathlib_dir), "status", "--porcelain"], text=True).strip(),
    "mathlib_oleans": mathlib_oleans,
    "lake_update_rc": r_upd.returncode,
    "lake_cache_rc": r_cache.returncode,
    "lakefile_b64": lakefile_b64,
    "setup_dt_s": round(time.time() - t0, 1),
}}), flush=True)
"""
        brc, bout, berr = _ssh_python(vm_name, created_zone, boot_py, timeout_s=900)
        setup = next((json.loads(ln[10:]) for ln in bout.splitlines() if ln.startswith("BOOT_JSON:")), None)
        if not setup:
            raise WeakBSDReplayError(f"Bootstrap failed rc={brc}: {bout[-300:]} {berr[-300:]}")
        lakefile_txt = base64.b64decode(setup.pop("lakefile_b64")).decode("utf-8", errors="replace")
        setup["radcom_audit"] = assert_radcom_scoping_valid(lakefile_txt)
        if (
            setup["head_sha"] != OPENAI_MATH_PINNED_SHA
            or setup["toolchain"] != PINNED_LEAN_TOOLCHAIN
            or not setup["mathlib_sha"].startswith(UNPATCHED_MATHLIB_SHA_PREFIX)
            or setup["git_dirty"]
            or setup["mathlib_dirty"]
        ):
            raise WeakBSDReplayError(f"Pinned source verification failed: {setup}")
        receipt["setup"] = setup
        _save_receipt(receipt)

        signed_get = mint_gcs_v4_signed_url(
            sa_json=sa_json,
            bucket=plan["checkpoint"]["bucket"],
            object_path=plan["checkpoint"]["object_path"],
            method="GET",
            content_type="",
            expires_sec=900,
        )
        restore_py = f"""
import hashlib, json, subprocess, time
from pathlib import Path
t0 = time.time()
tar_p = Path("/var/tmp/weakbsd_restore.tar.zst")
tar_p.unlink(missing_ok=True)
r = subprocess.run(["curl", "-sS", "-f", "-L", "-o", str(tar_p), {signed_get!r}], capture_output=True, text=True, timeout=600)
if r.returncode != 0 or not tar_p.is_file():
    print("RESTORE_JSON:" + json.dumps({{"ok": False, "error": f"curl_rc={{r.returncode}}"}}))
    raise SystemExit(0)
h = hashlib.sha256()
sz = 0
with tar_p.open("rb") as fh:
    for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
        h.update(chunk)
        sz += len(chunk)
got_sha = h.hexdigest()
if got_sha != {plan["checkpoint"]["expected_sha256"]!r}:
    tar_p.unlink(missing_ok=True)
    print("RESTORE_JSON:" + json.dumps({{"ok": False, "error": f"sha256_mismatch:{{got_sha}}", "bytes": sz}}))
    raise SystemExit(0)
build_dir = Path({proj_dir!r}) / ".lake/build/lib/lean"
build_dir.mkdir(parents=True, exist_ok=True)
ex = subprocess.run(["tar", "-C", str(build_dir), "-I", "zstd -d -T8", "-xf", str(tar_p)], capture_output=True, text=True, timeout=600)
tar_p.unlink(missing_ok=True)
restored_oleans = sum(1 for _ in build_dir.rglob("*.olean"))
print("RESTORE_JSON:" + json.dumps({{
    "ok": ex.returncode == 0 and restored_oleans >= {int(expected_oleans)},
    "bytes": sz,
    "sha256": got_sha,
    "sha256_match": True,
    "restored_oleans": restored_oleans,
    "dt_s": round(time.time() - t0, 1),
}}), flush=True)
"""
        rrc, rout, rerr = _ssh_python(vm_name, created_zone, restore_py, timeout_s=720)
        restore = next((json.loads(ln[13:]) for ln in rout.splitlines() if ln.startswith("RESTORE_JSON:")), None)
        if not restore or not restore.get("ok"):
            raise WeakBSDReplayError(f"Checkpoint restore failed rc={rrc}: {restore} {rerr[-250:]}")
        receipt["restore"] = restore
        _save_receipt(receipt)

        sh_p = "/tmp/step_leanchecker_fresh.sh"
        log_p = "/tmp/step_leanchecker_fresh.log"
        rc_p = "/tmp/step_leanchecker_fresh.rc"
        lc_script = render_stock_leanchecker_fresh_script(
            proj_dir=proj_dir,
            target=target,
            vm_max_map_count=vm_max_map_count,
            rc_path=rc_p,
        )
        lc_b64 = base64.b64encode(lc_script.encode("utf-8")).decode("ascii")
        launch_py = f"""
import base64, json, os, subprocess
from pathlib import Path
for p in ({log_p!r}, {rc_p!r}):
    Path(p).unlink(missing_ok=True)
sp = Path({sh_p!r})
sp.write_bytes(base64.b64decode({lc_b64!r}))
os.chmod(sp, 0o755)
with open({log_p!r}, "wb") as lf:
    proc = subprocess.Popen(["nohup", "/bin/bash", str(sp)], stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
print("LAUNCHED:" + json.dumps({{"pid": proc.pid}}), flush=True)
"""
        lrc, lout, lerr = _ssh_python(vm_name, created_zone, launch_py, timeout_s=60)
        if lrc != 0 or "LAUNCHED:" not in lout:
            raise WeakBSDReplayError(f"Detached launch failed rc={lrc}: {lout[-250:]} {lerr[-250:]}")

        poll_py = r"""
import json, re, subprocess
from pathlib import Path
mem_info = Path("/proc/meminfo").read_text()
mem_tot = int(re.search(r"MemTotal:\s+(\d+)", mem_info).group(1))
mem_avail = int(re.search(r"MemAvailable:\s+(\d+)", mem_info).group(1))
used_gib = round((mem_tot - mem_avail) / (1024 * 1024), 2)
ram_gib = round(mem_tot / (1024 * 1024), 2)
max_vma, procs = 0, 0
proc_rss_gib, proc_hwm_gib = 0.0, 0.0
for pid_dir in Path("/proc").iterdir():
    if not pid_dir.name.isdigit():
        continue
    try:
        comm = (pid_dir / "comm").read_text().strip()
        if "lean" in comm:
            procs += 1
            v = (pid_dir / "maps").read_bytes().count(b"\n")
            if v > max_vma:
                max_vma = v
            if comm == "leanchecker":
                st_txt = (pid_dir / "status").read_text(errors="replace")
                m_rss = re.search(r"VmRSS:\s+(\d+)\s+kB", st_txt)
                m_hwm = re.search(r"VmHWM:\s+(\d+)\s+kB", st_txt)
                if m_rss:
                    proc_rss_gib = round(int(m_rss.group(1)) / (1024 * 1024), 2)
                if m_hwm:
                    proc_hwm_gib = round(int(m_hwm.group(1)) / (1024 * 1024), 2)
    except OSError:
        pass
ps = subprocess.run(["ps", "-C", "leanchecker", "-o", "pcpu=,etime=,cputime="], capture_output=True, text=True).stdout.strip()
rc_p = Path("/tmp/step_leanchecker_fresh.rc")
log_p = Path("/tmp/step_leanchecker_fresh.log")
rc_val = int(rc_p.read_text().strip()) if rc_p.exists() and rc_p.read_text().strip() else None
log_txt = log_p.read_text(encoding="utf-8", errors="replace")[-8000:] if log_p.exists() else ""
print("POLL:" + json.dumps({
    "rc": rc_val,
    "used_gib": used_gib,
    "ram_gib": ram_gib,
    "proc_rss_gib": proc_rss_gib,
    "proc_hwm_gib": proc_hwm_gib,
    "max_vma": max_vma,
    "procs": procs,
    "ps": ps,
    "log": log_txt,
}))
"""
        lc_t0 = time.time()
        peak_sys_rss, peak_proc_rss, peak_proc_hwm = 0.0, 0.0, 0.0
        peak_vma = 0
        lc_rc: int | None = None
        lc_log, last_ps, abort_reason = "", "", ""
        last_hb, last_sample_t = 0.0, 0.0
        consec_errs = 0

        while True:
            time.sleep(max(5, int(poll_interval_s)))
            prc, pout, perr = _ssh_python(vm_name, created_zone, poll_py, timeout_s=75)
            st = next((json.loads(ln[5:]) for ln in pout.splitlines() if ln.startswith("POLL:")), None)
            if not st:
                consec_errs += 1
                if consec_errs >= 5:
                    abort_reason = f"5_consecutive_ssh_poll_failures:{perr[-180:]}"
                    lc_rc = -2
                    break
                continue
            consec_errs = 0
            now = time.time()
            tot_s = now - t0
            lc_s = now - lc_t0
            peak_sys_rss = max(peak_sys_rss, float(st["used_gib"]))
            peak_proc_rss = max(peak_proc_rss, float(st["proc_rss_gib"]))
            peak_proc_hwm = max(peak_proc_hwm, float(st["proc_hwm_gib"]))
            peak_vma = max(peak_vma, int(st["max_vma"]))
            lc_log = st["log"]
            last_ps = st.get("ps", "")

            if now - last_sample_t >= 300 or st["rc"] is not None:
                last_sample_t = now
                receipt["rss_samples"].append(
                    {
                        "lc_min": round(lc_s / 60.0, 2),
                        "sys_rss_gib": float(st["used_gib"]),
                        "proc_rss_gib": float(st["proc_rss_gib"]),
                        "proc_hwm_gib": float(st["proc_hwm_gib"]),
                        "max_vma": int(st["max_vma"]),
                        "ps": last_ps,
                    }
                )
                _save_receipt(receipt)

            if engine_tok and (now - last_hb >= rollup_interval_s):
                last_hb = now
                report_progress(
                    build_engine_rollup_payload(
                        run_id=run_id,
                        phase="leanchecker-fresh-gce",
                        built_modules=expected_oleans,
                        total_modules=expected_oleans,
                        rss_gib=float(st["used_gib"]),
                        ram_gib=float(st["ram_gib"]),
                        max_lean_vma=int(st["max_vma"]),
                        elapsed_s=tot_s,
                        est_cu=0.0,
                        note=f"Stock leanchecker --fresh ({lc_s/60:.1f}m, procHWM {peak_proc_hwm:.1f}GiB, vma={st['max_vma']})",
                        active=True,
                        model_label=model_label,
                    ),
                    token=engine_tok,
                )

            if peak_sys_rss > float(max_rss_gib):
                abort_reason = f"rss_guard_exceeded:{peak_sys_rss:.2f}>{max_rss_gib}"
                _ssh_run(vm_name, created_zone, "pkill -9 leanchecker || true", timeout_s=30)
                lc_rc = 137
                break
            if st["rc"] is not None:
                lc_rc = int(st["rc"])
                break
            if st["procs"] == 0 and st["rc"] is None:
                abort_reason = "process_exited_without_rc_file_possible_oom"
                lc_rc = 137
                break
            if tot_s >= int(max_wall_s):
                abort_reason = f"wall_timeout:{tot_s:.1f}s>={max_wall_s}s"
                _ssh_run(vm_name, created_zone, "pkill -9 leanchecker || true", timeout_s=30)
                lc_rc = 124
                break

        lc_elapsed = round(time.time() - lc_t0, 1)
        receipt["leanchecker_fresh"] = {
            "command": f"lake env leanchecker --fresh {target}",
            "rc": lc_rc,
            "elapsed_s": lc_elapsed,
            "peak_sys_rss_gib": peak_sys_rss,
            "peak_proc_rss_gib": peak_proc_rss,
            "peak_proc_hwm_gib": peak_proc_hwm,
            "peak_vma": peak_vma,
            "final_ps": last_ps,
            "abort_reason": abort_reason,
            "log": lc_log,
        }
        _save_receipt(receipt)

        clean_b64 = base64.b64encode(render_module_mode_clay_audit_lean().encode("utf-8")).decode("ascii")
        post_py = f"""
import base64, json, os, subprocess, time
from pathlib import Path
Path("/tmp/audit_weakbsd_clean.lean").write_bytes(base64.b64decode({clean_b64!r}))
env = os.environ.copy()
env["PATH"] = str(Path.home() / ".elan/bin") + ":" + env.get("PATH", "")
t1 = time.time()
p1 = subprocess.run(["lake", "env", "lean", "/tmp/audit_weakbsd_clean.lean"], cwd={proj_dir!r}, env=env, capture_output=True, text=True, timeout=600)
t2 = time.time()
p2 = subprocess.run(["lake", "env", "lean", "ComparatorChallenges/BSD.lean"], cwd={proj_dir!r}, env=env, capture_output=True, text=True, timeout=600)
t3 = time.time()
p3 = subprocess.run(["lake", "env", "lean", "OAI/NumberTheory/BSD/WeakBSD.lean"], cwd={proj_dir!r}, env=env, capture_output=True, text=True, timeout=600)
print("POST_JSON:" + json.dumps({{
    "axiom_defeq": {{"rc": p1.returncode, "dt_s": round(time.time() - t1, 1), "stdout": p1.stdout, "stderr": p1.stderr[-1500:]}},
    "comparator_bsd_elab": {{"rc": p2.returncode, "dt_s": round(time.time() - t2, 1), "stdout": p2.stdout[-1500:], "stderr": p2.stderr[-1500:]}},
    "weakbsd_src_elab": {{"rc": p3.returncode, "dt_s": round(time.time() - t3, 1), "stdout": p3.stdout[-1500:], "stderr": p3.stderr[-1500:]}},
}}), flush=True)
"""
        _, post_out, post_err = _ssh_python(vm_name, created_zone, post_py, timeout_s=900)
        post_info = next((json.loads(ln[10:]) for ln in post_out.splitlines() if ln.startswith("POST_JSON:")), {"err": post_err[-300:]})
        receipt["post_checks"] = post_info

        verdict = evaluate_gce_highmem_verdict(
            leanchecker_rc=lc_rc,
            axiom_defeq_rc=post_info.get("axiom_defeq", {}).get("rc"),
            axiom_defeq_stdout=str(post_info.get("axiom_defeq", {}).get("stdout", "")),
            comparator_bsd_rc=post_info.get("comparator_bsd_elab", {}).get("rc"),
            weakbsd_src_rc=post_info.get("weakbsd_src_elab", {}).get("rc"),
        )
        tot_s = round(time.time() - t0, 1)
        receipt["total_elapsed_s"] = tot_s
        receipt["est_gross_credit_usd"] = round(tot_s / 3600.0 * usd_per_hr, 3)
        receipt["verdict"] = verdict
        receipt["status"] = verdict["status"]
        receipt["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        _save_receipt(receipt)

        if engine_tok:
            report_progress(
                build_engine_rollup_payload(
                    run_id=run_id,
                    phase="complete",
                    built_modules=expected_oleans,
                    total_modules=expected_oleans,
                    rss_gib=peak_sys_rss,
                    ram_gib=ram_gib_live,
                    max_lean_vma=peak_vma,
                    elapsed_s=tot_s,
                    est_cu=0.0,
                    note=f"VERDICT={verdict['status']} · stock leanchecker --fresh rc={lc_rc} ({lc_elapsed/60:.1f}m, procHWM {peak_proc_hwm:.1f}GiB, vma={peak_vma})",
                    kind="ok" if verdict["passed"] else "warn",
                    active=False,
                    model_label=model_label,
                ),
                token=engine_tok,
            )
        return 0 if verdict["passed"] else 1
    finally:
        try:
            if vm_zone:
                deleted = _delete_vm(vm_zone)
                receipt["teardown"] = {"ok": deleted.confirmed, "vm": vm_name, "zone": vm_zone, "detail": deleted.detail}
                _save_receipt(receipt)
                if not deleted.confirmed:
                    raise MachineMayBeRunningError(
                        f"MACHINE MAY STILL BE RUNNING (and billing): VM {vm_name} in {vm_zone} "
                        f"({deleted.detail}). Google deletes it at the latest "
                        f"{max_run_duration_s / 3600.0:.1f} h after its start."
                    )
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGINT, prev_sigint)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="CNL-20261220-BEA0 Wave 2 — Detached 0-LLM-Token WeakBSD Kernel Replay Runner"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Validate and print zero-PII replay plan JSON")
    p_plan.add_argument("--run-id", default=f"weakbsd-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    p_plan.add_argument("--slot", default=DEFAULT_SLOT, choices=ALLOWED_SLOTS)
    p_plan.add_argument("--session", default=DEFAULT_SESSION_NAME)
    p_plan.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    p_plan.add_argument("--gcs-bucket", default="")

    sub.add_parser("emit-shim", help="Print LD_PRELOAD .olean MMAP=OFF C shim source")

    p_rad = sub.add_parser("audit-radcom", help="Audit lakefile.lean for strict scoped radcomOptions")
    p_rad.add_argument("--lakefile", required=True)

    p_g21 = sub.add_parser("g2-1-canary", help="Execute Gate G2-1 30-min TPU v5e-1 canary")
    p_g21.add_argument("--slot", default=DEFAULT_SLOT, choices=ALLOWED_SLOTS)
    p_g21.add_argument("--session", default=DEFAULT_SESSION_NAME)
    p_g21.add_argument("--run-id", default="")
    p_g21.add_argument("--gcs-bucket", required=True)
    p_g21.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    p_g21.add_argument("--targets", nargs="+", default=list(CANARY_REQUIRED_TARGETS))
    p_g21.add_argument("--receipt", required=True)
    p_g21.add_argument("--sa-op-doc", default="")
    p_g21.add_argument("--impersonate-sa", default="")
    p_g21.add_argument("--keep-vm-on-pass", action="store_true")
    p_g21.add_argument(
        "--skip-provision",
        action="store_true",
        help="Take over the running --session. It is stopped at the end, so name only one that you started",
    )
    p_g21.add_argument("--min-modules", type=int, default=G2_1_MIN_MODULES)
    p_g21.add_argument("--timebox-minutes", type=float, default=G2_1_TIMEBOX_MINUTES)

    p_full = sub.add_parser("launch-detached-full", help="Launch detached full WeakBSD replay inside live VM")
    p_full.add_argument("--slot", default=DEFAULT_SLOT, choices=ALLOWED_SLOTS)
    p_full.add_argument("--session", default=DEFAULT_SESSION_NAME)
    p_full.add_argument("--proj-dir", default="/content/weakbsd/openai-math/lean")
    p_full.add_argument("--run-id", required=True)
    p_full.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    p_full.add_argument("--targets", nargs="+", default=list(FULL_REPLAY_TARGETS))

    p_st = sub.add_parser("status", help="Poll live VM replay status")
    p_st.add_argument("--slot", default=DEFAULT_SLOT, choices=ALLOWED_SLOTS)
    p_st.add_argument("--session", default=DEFAULT_SESSION_NAME)
    p_st.add_argument("--proj-dir", default="/content/weakbsd/openai-math/lean")
    p_st.add_argument("--run-id", required=True)

    p_watch = sub.add_parser("watch", help="Run detached host-side watcher (periodic ckpts + live rollups + K2 kill)")
    p_watch.add_argument("--slot", default=DEFAULT_SLOT, choices=ALLOWED_SLOTS)
    p_watch.add_argument("--session", default=DEFAULT_SESSION_NAME)
    p_watch.add_argument("--proj-dir", default="/content/weakbsd/openai-math/lean")
    p_watch.add_argument("--run-id", required=True)
    p_watch.add_argument("--gcs-bucket", required=True)
    p_watch.add_argument("--receipt", required=True)
    p_watch.add_argument("--sa-op-doc", default="")
    p_watch.add_argument("--impersonate-sa", default="")
    p_watch.add_argument("--poll-interval", type=int, default=60)
    p_watch.add_argument("--ckpt-interval", type=int, default=CHECKPOINT_INTERVAL_SECONDS)
    p_watch.add_argument("--rollup-interval", type=int, default=180)
    p_watch.add_argument("--initial-built", type=int, default=0)
    p_watch.add_argument("--total-modules", type=int, default=EXPECTED_WEAKBSD_TOTAL_MODULES)

    p_resume = sub.add_parser("resume-full", help="Provision TPU v5e-1, restore GCS checkpoint (zero VM secrets) & run full WeakBSD replay")
    p_resume.add_argument("--slot", default=DEFAULT_SLOT, choices=ALLOWED_SLOTS)
    p_resume.add_argument("--session", default=DEFAULT_SESSION_NAME)
    p_resume.add_argument("--run-id", default=f"resume-tpu5e1-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    p_resume.add_argument("--gcs-bucket", required=True)
    p_resume.add_argument("--resume-run-id", required=True)
    p_resume.add_argument("--resume-ckpt", default="ckpt-001.tar.zst")
    p_resume.add_argument("--resume-sha256", default="")
    p_resume.add_argument("--jobs", type=int, default=10)
    p_resume.add_argument("--targets", nargs="+", default=list(FULL_REPLAY_TARGETS))
    p_resume.add_argument("--receipt", required=True)
    p_resume.add_argument("--sa-op-doc", default="")
    p_resume.add_argument("--impersonate-sa", default="")
    p_resume.add_argument("--poll-interval", type=int, default=60)
    p_resume.add_argument("--ckpt-interval", type=int, default=1800)
    p_resume.add_argument("--rollup-interval", type=int, default=180)

    p_stop = sub.add_parser("stop", help="Safely stop owned exp-weakbsd-* session (refuses siblings)")
    p_stop.add_argument("--slot", default=DEFAULT_SLOT, choices=ALLOWED_SLOTS)
    p_stop.add_argument("--session", default=DEFAULT_SESSION_NAME)
    p_stop.add_argument(
        "--started-by-me",
        action="store_true",
        help="You started this session. Without it a running session is refused, because another run may own it",
    )

    p_gce = sub.add_parser(
        "gce-highmem-verify",
        help="Verify stock Lean v4.34.1 leanchecker --fresh on ephemeral zero-SA GCE >=256 GiB VM (zero LD_PRELOAD)",
    )
    p_gce.add_argument("--run-id", default=f"weakbsd-gce256-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    p_gce.add_argument("--gcloud-config", required=True, help="Named gcloud CLI configuration (never hardcoded)")
    p_gce.add_argument("--vm-name", default=f"exp-weakbsd-lc256-{dt.datetime.now(dt.timezone.utc).strftime('%H%M%S')}")
    p_gce.add_argument("--zones", nargs="+", default=list(GCE_HIGHMEM_DEFAULT_ZONES))
    p_gce.add_argument("--machine-type", default=GCE_HIGHMEM_DEFAULT_MACHINE, choices=GCE_HIGHMEM_ALLOWED_MACHINES)
    p_gce.add_argument("--boot-disk-gb", type=int, default=GCE_HIGHMEM_DEFAULT_BOOT_DISK_GB)
    p_gce.add_argument("--max-run-duration-s", type=int, default=GCE_HIGHMEM_DEFAULT_MAX_RUN_DURATION_S)
    p_gce.add_argument("--vm-max-map-count", type=int, default=GCE_HIGHMEM_MIN_VM_MAX_MAP_COUNT)
    p_gce.add_argument("--gcs-bucket", required=True)
    p_gce.add_argument("--source-run-id", required=True)
    p_gce.add_argument("--source-ckpt", default="ckpt-006.tar.zst")
    p_gce.add_argument("--expected-sha256", required=True)
    p_gce.add_argument("--target", default="OAI.NumberTheory.BSD.WeakBSD")
    p_gce.add_argument("--receipt", required=True)
    p_gce.add_argument("--sa-op-doc", default="")
    p_gce.add_argument("--max-rss-gib", type=float, default=GCE_HIGHMEM_DEFAULT_MAX_RSS_GIB)
    p_gce.add_argument("--max-wall-s", type=int, default=GCE_HIGHMEM_DEFAULT_MAX_WALL_S)
    p_gce.add_argument("--poll-interval", type=int, default=60)
    p_gce.add_argument("--rollup-interval", type=int, default=180)
    p_gce.add_argument("--min-cpu-platform", default="Intel Ice Lake")
    p_gce.add_argument("--usd-per-hour", type=float, default=None, help="Price of the VM (default: from its vCPU count)")
    p_gce.add_argument("--gcp-credit-usd", type=float, default=0.0, help="Credit that covers this run; the rest may be at most $0.50")
    p_gce.add_argument("--dry-run", action="store_true", help="Print validated zero-PII plan & gcloud command preview without creating a VM")

    args = ap.parse_args(argv)
    exit_on_sigterm()
    if getattr(args, "run_id", "") and not RUN_ID_RE.match(args.run_id):
        ap.error(f"invalid --run-id {args.run_id!r}")  # the first status message would fail on it
    if args.cmd == "plan":
        plan = build_replay_plan(
            run_id=args.run_id,
            slot=args.slot,
            session_name=args.session,
            jobs=args.jobs,
            gcs_bucket=args.gcs_bucket,
        )
        print(json.dumps(plan, indent=2))
        return 0

    if args.cmd == "emit-shim":
        print(generate_olean_nommap_shim_c())
        return 0

    if args.cmd == "audit-radcom":
        txt = Path(args.lakefile).read_text(encoding="utf-8", errors="replace")
        res = audit_radcom_lakefile_scoping(txt)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    if args.cmd == "g2-1-canary":
        rec = run_g2_1_canary(
            session=args.session,
            slot=args.slot,
            run_id=args.run_id,
            gcs_bucket=args.gcs_bucket,
            jobs=args.jobs,
            targets=args.targets,
            receipt_path=Path(args.receipt),
            keep_vm_on_pass=args.keep_vm_on_pass,
            sa_op_doc=args.sa_op_doc,
            impersonate_sa=args.impersonate_sa,
            min_modules=args.min_modules,
            timebox_minutes=args.timebox_minutes,
            skip_provision=args.skip_provision,
        )
        print(json.dumps(rec, indent=2))
        return 0 if rec.get("gate_evaluation", {}).get("passed") else 1

    if args.cmd == "launch-detached-full":
        res = launch_detached_full_replay(
            args.session,
            proj_dir=args.proj_dir,
            run_id=args.run_id,
            slot=args.slot,
            targets=args.targets,
            jobs=args.jobs,
            owned_sessions=(args.session,),
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "status":
        st = poll_vm_status(
            args.session,
            proj_dir=args.proj_dir,
            run_id=args.run_id,
            slot=args.slot,
            owned_sessions=(args.session,),
        )
        print(json.dumps(st, indent=2))
        return 0 if "error" not in st else 1

    if args.cmd == "watch":
        return watch_detached_replay(
            session=args.session,
            slot=args.slot,
            proj_dir=args.proj_dir,
            run_id=args.run_id,
            gcs_bucket=args.gcs_bucket,
            receipt_path=Path(args.receipt),
            sa_op_doc=args.sa_op_doc,
            impersonate_sa=args.impersonate_sa,
            poll_interval_s=args.poll_interval,
            ckpt_interval_s=args.ckpt_interval,
            rollup_interval_s=args.rollup_interval,
            initial_built=args.initial_built,
            total_modules=args.total_modules,
        )

    if args.cmd == "resume-full":
        return resume_full_replay(
            session=args.session,
            slot=args.slot,
            run_id=args.run_id,
            gcs_bucket=args.gcs_bucket,
            resume_run_id=args.resume_run_id,
            resume_ckpt=args.resume_ckpt,
            resume_sha256=args.resume_sha256,
            jobs=args.jobs,
            targets=args.targets,
            receipt_path=Path(args.receipt),
            sa_op_doc=args.sa_op_doc,
            impersonate_sa=args.impersonate_sa,
            poll_interval_s=args.poll_interval,
            ckpt_interval_s=args.ckpt_interval,
            rollup_interval_s=args.rollup_interval,
        )

    if args.cmd == "stop":
        if args.started_by_me:
            res = stop_session_safely(args.session, slot=args.slot, owned_sessions=(args.session,))
        else:
            try:
                res = stop_session_safely(
                    args.session, slot=args.slot, pre_existing_sessions=list_slot_sessions(args.slot)
                )
            except (SiblingSessionProtectionError, WeakBSDReplayError) as exc:
                print(f"{exc}. Nothing was stopped. If you started {args.session}, add --started-by-me.")
                return 1
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    if args.cmd == "gce-highmem-verify":
        min_cpu = args.min_cpu_platform or None
        if args.dry_run:
            plan = build_gce_highmem_verify_plan(
                run_id=args.run_id,
                gcloud_config=args.gcloud_config,
                vm_name=args.vm_name,
                zones=args.zones,
                machine_type=args.machine_type,
                boot_disk_gb=args.boot_disk_gb,
                max_run_duration_s=args.max_run_duration_s,
                vm_max_map_count=args.vm_max_map_count,
                gcs_bucket=args.gcs_bucket,
                source_run_id=args.source_run_id,
                source_ckpt=args.source_ckpt,
                expected_sha256=args.expected_sha256,
                target=args.target,
                max_rss_gib=args.max_rss_gib,
                max_wall_s=args.max_wall_s,
                min_cpu_platform=min_cpu,
            )
            print(json.dumps(plan, indent=2))
            return 0
        return run_gce_highmem_leanchecker(
            run_id=args.run_id,
            gcloud_config=args.gcloud_config,
            vm_name=args.vm_name,
            gcs_bucket=args.gcs_bucket,
            source_run_id=args.source_run_id,
            source_ckpt=args.source_ckpt,
            expected_sha256=args.expected_sha256,
            receipt_path=Path(args.receipt),
            zones=args.zones,
            machine_type=args.machine_type,
            boot_disk_gb=args.boot_disk_gb,
            max_run_duration_s=args.max_run_duration_s,
            vm_max_map_count=args.vm_max_map_count,
            target=args.target,
            sa_op_doc=args.sa_op_doc,
            max_rss_gib=args.max_rss_gib,
            max_wall_s=args.max_wall_s,
            poll_interval_s=args.poll_interval,
            rollup_interval_s=args.rollup_interval,
            min_cpu_platform=min_cpu,
            est_gross_usd_per_hr=args.usd_per_hour,
            gcp_credit_usd=args.gcp_credit_usd,
        )

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
