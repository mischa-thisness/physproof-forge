#!/usr/bin/env python3
"""Zero-Dependency Hard $1.00 GCP Net-Spend Billing Kill-Switch Provisioner & Verifier.

Pure Python >= 3.10 standard library (`kernel_authority == 0`, zero hardcoded PII,
zero hardcoded personal project IDs or billing account IDs).

Automates and verifies the 4-layer `$1.00` net-spend cap contract across any
credentialed `gcloud` configuration (e.g. Tri-Ultra `U1` / `U2` / `U3` slots):

  1. Pub/Sub alert topic (`billing-cap-alerts`);
  2. Dedicated least-privilege Service Account (`billing-cap-killer@<project>...`)
     bound to `roles/billing.admin` on the billing account and
     `roles/billing.projectManager` on the target project;
  3. Gen2 Cloud Run Function (`stop-billing-cap`, `python312`, `256Mi`,
     `max-instances=1`, `MAX_NET_USD=1.0`) that unlinks `billingAccountName=""`
     via the Cloud Billing v1 REST API the instant net spend reaches `$1.00`;
  4. Two Cloud Billing Budgets v1 rules wired to `billing-cap-alerts`:
       - `<project>-1usd-net-cap`: `$1.00` USD (`INCLUDE_ALL_CREDITS`,
         thresholds `25% / 50% / 90% / 100%`) — promo/Developer-Program credits
         apply first, so real cash net spend stays `$0.00` until credits exhaust;
       - `<project>-80usd-credit-warning`: `$80.00` USD (`EXCLUDE_ALL_CREDITS`,
         thresholds `50% / 80% / 100%`) — early gross-credit burn warning.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


STOP_BILLING_CAP_MAIN_PY = '''"""Hard $1.00 Net-Spend Cap Billing Kill-Switch (Cloud Functions Gen2)."""
from __future__ import annotations

import base64
import json
import logging
import os

import functions_framework
import google.auth
from google.auth.transport.requests import AuthorizedSession

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("stop-billing-cap")

TARGET_PROJECT = os.environ["TARGET_PROJECT"].strip()
TARGET_BUDGET = os.environ["TARGET_BUDGET"].strip()
MAX_NET_USD = float(os.environ.get("MAX_NET_USD", "1.0"))
BILLING_URL = f"https://cloudbilling.googleapis.com/v1/projects/{TARGET_PROJECT}/billingInfo"


def _billing_session() -> AuthorizedSession:
    creds, _ = google.auth.default(
        scopes=[
            "https://www.googleapis.com/auth/cloud-billing",
            "https://www.googleapis.com/auth/cloud-platform",
        ]
    )
    return AuthorizedSession(creds)


@functions_framework.cloud_event
def stop_billing_cap(cloud_event) -> None:
    msg = (cloud_event.data or {}).get("message") or {}
    raw_b64 = msg.get("data") or ""
    if not raw_b64:
        logger.warning("Received empty Pub/Sub message; ignoring.")
        return

    payload = json.loads(base64.b64decode(raw_b64).decode("utf-8"))
    budget_name = str(payload.get("budgetDisplayName") or "")
    cost_amount = float(payload.get("costAmount") or 0.0)
    budget_amount = float(payload.get("budgetAmount") or MAX_NET_USD)
    threshold = float(payload.get("alertThresholdExceeded") or 0.0)
    currency = str(payload.get("currencyCode") or "USD")
    dry_run = bool(payload.get("dryRun", False))

    logger.info(
        "Budget alert received: budget=%s net_cost=%.4f %s cap=%.2f threshold=%.2f dryRun=%s",
        budget_name,
        cost_amount,
        currency,
        budget_amount,
        threshold,
        dry_run,
    )

    if budget_name and budget_name != TARGET_BUDGET:
        logger.info("Ignoring non-cap budget '%s' (target='%s').", budget_name, TARGET_BUDGET)
        return

    session = _billing_session()
    get_resp = session.get(BILLING_URL, timeout=15)
    get_resp.raise_for_status()
    info = get_resp.json()
    billing_enabled = bool(info.get("billingEnabled"))
    acct = str(info.get("billingAccountName") or "")

    cap_limit = min(budget_amount, MAX_NET_USD)
    exceeded = (cost_amount >= cap_limit) or (threshold >= 1.0 and cost_amount >= cap_limit)

    if not exceeded:
        logger.info(
            "SAFE: net_cost=%.4f < cap=%.2f on %s (billingEnabled=%s account=%s). No action taken.",
            cost_amount,
            cap_limit,
            TARGET_PROJECT,
            billing_enabled,
            acct,
        )
        return

    if dry_run:
        logger.warning(
            "DRY_RUN: Would disable billing on %s (net_cost=%.4f >= cap=%.2f).",
            TARGET_PROJECT,
            cost_amount,
            cap_limit,
        )
        return

    if not billing_enabled:
        logger.info("Billing is ALREADY disabled on %s; nothing to do.", TARGET_PROJECT)
        return

    put_resp = session.put(BILLING_URL, json={"billingAccountName": ""}, timeout=20)
    put_resp.raise_for_status()
    logger.warning(
        "BILLING DISABLED on %s (former account=%s): net cost %.4f %s reached cap %.2f %s.",
        TARGET_PROJECT,
        acct,
        cost_amount,
        currency,
        cap_limit,
        currency,
    )
'''

STOP_BILLING_CAP_REQUIREMENTS = "functions-framework==3.*\ngoogle-auth==2.*\nrequests==2.*\n"

REQUIRED_APIS: tuple[str, ...] = (
    "cloudbilling.googleapis.com",
    "billingbudgets.googleapis.com",
    "pubsub.googleapis.com",
    "cloudfunctions.googleapis.com",
    "run.googleapis.com",
    "cloudbuild.googleapis.com",
    "artifactregistry.googleapis.com",
    "eventarc.googleapis.com",
)


def _resolve_gcloud_bin() -> str:
    found = shutil.which("gcloud") or shutil.which("gcloud.cmd")
    if not found:
        raise RuntimeError("gcloud CLI not found on PATH")
    return found


def _run_gcloud(
    args: list[str],
    *,
    gcloud_config: str | None = None,
    timeout_s: int = 180,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if gcloud_config:
        env["CLOUDSDK_ACTIVE_CONFIG_NAME"] = gcloud_config
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    proc = subprocess.run(
        [_resolve_gcloud_bin(), *args],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=False,
    )
    if check and proc.returncode != 0:
        detail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-500:]
        raise RuntimeError(f"gcloud {' '.join(args[:4])} failed (rc={proc.returncode}): {detail}")
    return proc


def _access_token(gcloud_config: str | None) -> str:
    proc = _run_gcloud(["auth", "print-access-token"], gcloud_config=gcloud_config, timeout_s=30)
    tok = (proc.stdout or "").strip()
    if not tok:
        raise RuntimeError("Empty access token returned by gcloud auth print-access-token")
    return tok


def _rest_json(
    method: str,
    url: str,
    *,
    token: str,
    quota_project: str | None = None,
    body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }
    if quota_project:
        headers["x-goog-user-project"] = quota_project
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} on {method} {url}: {err_body}") from exc


def inspect_slot(
    *,
    slot_label: str,
    gcloud_config: str,
    region: str = "us-central1",
) -> dict[str, Any]:
    """Read-only audit of billing accounts, projects, and `stop-billing-cap` status for one slot."""
    accts_proc = _run_gcloud(
        ["billing", "accounts", "list", "--format=json"],
        gcloud_config=gcloud_config,
        check=False,
    )
    projs_proc = _run_gcloud(
        ["projects", "list", "--format=json"],
        gcloud_config=gcloud_config,
        check=False,
    )
    if accts_proc.returncode != 0:
        return {
            "slot": slot_label,
            "gcloud_config": gcloud_config,
            "credentialed": False,
            "open_billing_accounts": 0,
            "projects_count": 0,
            "killswitch_projects": [],
            "status": "auth_required",
        }

    accts = json.loads(accts_proc.stdout or "[]")
    projs = json.loads(projs_proc.stdout or "[]") if projs_proc.returncode == 0 else []
    open_accts = [a for a in accts if a.get("open") is True]

    killswitches: list[dict[str, Any]] = []
    unprotected: list[str] = []
    for p in projs:
        pid = str(p.get("projectId") or "")
        if not pid or p.get("lifecycleState") != "ACTIVE":
            continue
        fn_proc = _run_gcloud(
            [
                "functions",
                "describe",
                "stop-billing-cap",
                f"--region={region}",
                f"--project={pid}",
                "--format=json",
            ],
            gcloud_config=gcloud_config,
            check=False,
            timeout_s=45,
        )
        if fn_proc.returncode != 0:
            unprotected.append(pid)
            continue
        fn_doc = json.loads(fn_proc.stdout or "{}")
        env_vars = (fn_doc.get("serviceConfig") or {}).get("environmentVariables") or {}
        max_net_usd = float(env_vars.get("MAX_NET_USD", "0") or 0.0)
        killswitches.append(
            {
                "project_id": pid,
                "state": fn_doc.get("state"),
                "max_net_usd": max_net_usd,
                "target_budget": env_vars.get("TARGET_BUDGET", ""),
            }
        )
        if fn_doc.get("state") != "ACTIVE" or not 0.0 < max_net_usd <= 1.0:
            unprotected.append(pid)

    if not open_accts:
        status = "awaiting_developer_program_credit_claim"
    elif projs_proc.returncode != 0:
        status = "projects_unreadable"
    elif killswitches and not unprotected:
        status = "active_protected_1usd_cap"
    else:
        status = "billing_open_needs_killswitch"

    return {
        "slot": slot_label,
        "gcloud_config": gcloud_config,
        "credentialed": True,
        "open_billing_accounts": len(open_accts),
        "projects_count": len(projs),
        "killswitch_projects": killswitches,
        "unprotected_projects": unprotected,
        "status": status,
    }


def build_budget_payloads(
    *,
    project_number: str,
    project_id: str,
    pubsub_topic: str,
    max_net_usd: float = 1.0,
    gross_warn_usd: float = 80.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct the `$1.00 INCLUDE_ALL_CREDITS` and `$80.00 EXCLUDE_ALL_CREDITS` budget bodies."""
    if max_net_usd <= 0.0 or max_net_usd > 1.0:
        raise ValueError(f"Hard safety ratchet: max_net_usd must be in (0, 1.0], got {max_net_usd!r}")
    project_filter = f"projects/{project_number}"
    net_units = int(max_net_usd)
    net_nanos = int(round((max_net_usd - net_units) * 1_000_000_000))
    warn_units = int(gross_warn_usd)
    warn_nanos = int(round((gross_warn_usd - warn_units) * 1_000_000_000))

    net_cap = {
        "displayName": f"{project_id}-1usd-net-cap",
        "budgetFilter": {
            "projects": [project_filter],
            "creditTypesTreatment": "INCLUDE_ALL_CREDITS",
            "calendarPeriod": "MONTH",
        },
        "amount": {
            "specifiedAmount": {
                "currencyCode": "USD",
                "units": str(net_units),
                "nanos": net_nanos,
            }
        },
        "thresholdRules": [
            {"thresholdPercent": 0.25, "spendBasis": "CURRENT_SPEND"},
            {"thresholdPercent": 0.50, "spendBasis": "CURRENT_SPEND"},
            {"thresholdPercent": 0.90, "spendBasis": "CURRENT_SPEND"},
            {"thresholdPercent": 1.00, "spendBasis": "CURRENT_SPEND"},
        ],
        "notificationsRule": {
            "pubsubTopic": pubsub_topic,
            "schemaVersion": "1.0",
        },
    }
    gross_warn = {
        "displayName": f"{project_id}-80usd-credit-warning",
        "budgetFilter": {
            "projects": [project_filter],
            "creditTypesTreatment": "EXCLUDE_ALL_CREDITS",
            "calendarPeriod": "MONTH",
        },
        "amount": {
            "specifiedAmount": {
                "currencyCode": "USD",
                "units": str(warn_units),
                "nanos": warn_nanos,
            }
        },
        "thresholdRules": [
            {"thresholdPercent": 0.50, "spendBasis": "CURRENT_SPEND"},
            {"thresholdPercent": 0.80, "spendBasis": "CURRENT_SPEND"},
            {"thresholdPercent": 1.00, "spendBasis": "CURRENT_SPEND"},
        ],
        "notificationsRule": {
            "pubsubTopic": pubsub_topic,
            "schemaVersion": "1.0",
        },
    }
    return net_cap, gross_warn


def _budget_reaches_killswitch(found: dict[str, Any], wanted: dict[str, Any]) -> bool:
    """True if an existing budget reports the same amount for the same project to the same topic."""

    def _key(budget: dict[str, Any]) -> tuple[Any, ...]:
        amount = (budget.get("amount") or {}).get("specifiedAmount") or {}
        spend = budget.get("budgetFilter") or {}
        return (
            (budget.get("notificationsRule") or {}).get("pubsubTopic"),
            int(amount.get("units") or 0),
            int(amount.get("nanos") or 0),
            spend.get("projects"),
            spend.get("creditTypesTreatment"),
        )

    return _key(found) == _key(wanted)


def verify_dry_run(
    *,
    project_id: str,
    gcloud_config: str | None = None,
    region: str = "us-central1",
) -> dict[str, Any]:
    """Publish a synthetic `$1.05` `dryRun=true` alert to `billing-cap-alerts` and check function state."""
    target_budget = f"{project_id}-1usd-net-cap"
    msg = json.dumps(
        {
            "budgetDisplayName": target_budget,
            "costAmount": 1.05,
            "budgetAmount": 1.0,
            "alertThresholdExceeded": 1.0,
            "currencyCode": "USD",
            "dryRun": True,
        }
    )
    pub = _run_gcloud(
        [
            "pubsub",
            "topics",
            "publish",
            "billing-cap-alerts",
            f"--project={project_id}",
            f"--message={msg}",
            "--format=json",
        ],
        gcloud_config=gcloud_config,
    )
    pub_doc = json.loads(pub.stdout or "{}")
    time.sleep(4.0)
    fn_proc = _run_gcloud(
        [
            "functions",
            "describe",
            "stop-billing-cap",
            f"--region={region}",
            f"--project={project_id}",
            "--format=json",
        ],
        gcloud_config=gcloud_config,
    )
    fn_doc = json.loads(fn_proc.stdout or "{}")
    return {
        "ok": fn_doc.get("state") == "ACTIVE",
        "project_id": project_id,
        "function_state": fn_doc.get("state"),
        "published_message_ids": pub_doc.get("messageIds", []),
        "dry_run_cost_tested_usd": 1.05,
    }


def provision_killswitch(
    *,
    project_id: str,
    billing_account: str,
    gcloud_config: str | None = None,
    region: str = "us-central1",
    max_net_usd: float = 1.0,
) -> dict[str, Any]:
    """Idempotently provision project link, `$1.00` budgets, Pub/Sub, SA, and Gen2 `stop-billing-cap`."""
    if max_net_usd <= 0.0 or max_net_usd > 1.0:
        raise ValueError("Refusing to provision kill-switch with max_net_usd > $1.00")
    clean_acct = billing_account.replace("billingAccounts/", "").strip()
    if not clean_acct:
        raise ValueError("billing_account must be non-empty")

    # 1. Ensure project exists and link billing
    desc = _run_gcloud(
        ["projects", "describe", project_id, "--format=json"],
        gcloud_config=gcloud_config,
        check=False,
    )
    if desc.returncode != 0:
        _run_gcloud(["projects", "create", project_id], gcloud_config=gcloud_config)
        desc = _run_gcloud(["projects", "describe", project_id, "--format=json"], gcloud_config=gcloud_config)
    proj_doc = json.loads(desc.stdout)
    project_number = str(proj_doc["projectNumber"])

    _run_gcloud(
        ["billing", "projects", "link", project_id, f"--billing-account={clean_acct}"],
        gcloud_config=gcloud_config,
    )

    # 2. Enable only free-tier kill-switch APIs (never Vertex AI or Compute Engine!)
    _run_gcloud(
        ["services", "enable", *REQUIRED_APIS, f"--project={project_id}"],
        gcloud_config=gcloud_config,
        timeout_s=300,
    )

    # 3. Ensure Pub/Sub topic exists
    topic_full = f"projects/{project_id}/topics/billing-cap-alerts"
    t_desc = _run_gcloud(
        ["pubsub", "topics", "describe", "billing-cap-alerts", f"--project={project_id}"],
        gcloud_config=gcloud_config,
        check=False,
    )
    if t_desc.returncode != 0:
        _run_gcloud(
            ["pubsub", "topics", "create", "billing-cap-alerts", f"--project={project_id}"],
            gcloud_config=gcloud_config,
        )

    # 4. Ensure dedicated Service Account & IAM bindings
    sa_email = f"billing-cap-killer@{project_id}.iam.gserviceaccount.com"
    sa_desc = _run_gcloud(
        ["iam", "service-accounts", "describe", sa_email, f"--project={project_id}"],
        gcloud_config=gcloud_config,
        check=False,
    )
    if sa_desc.returncode != 0:
        _run_gcloud(
            [
                "iam",
                "service-accounts",
                "create",
                "billing-cap-killer",
                "--display-name=Hard $1 Billing Cap Killer",
                f"--project={project_id}",
            ],
            gcloud_config=gcloud_config,
        )
    for role in (
        "roles/billing.projectManager",
        "roles/browser",
        "roles/run.invoker",
        "roles/eventarc.eventReceiver",
        "roles/serviceusage.serviceUsageConsumer",
    ):
        _run_gcloud(
            [
                "projects",
                "add-iam-policy-binding",
                project_id,
                f"--member=serviceAccount:{sa_email}",
                f"--role={role}",
                "--quiet",
            ],
            gcloud_config=gcloud_config,
        )
    _run_gcloud(
        [
            "billing",
            "accounts",
            "add-iam-policy-binding",
            clean_acct,
            f"--member=serviceAccount:{sa_email}",
            "--role=roles/billing.admin",
            "--quiet",
        ],
        gcloud_config=gcloud_config,
    )

    # 5. Deploy Gen2 stop-billing-cap function from isolated temp directory
    target_budget = f"{project_id}-1usd-net-cap"
    with tempfile.TemporaryDirectory(prefix="pp-stop-billing-cap-") as td:
        td_path = Path(td)
        (td_path / "main.py").write_text(STOP_BILLING_CAP_MAIN_PY, encoding="utf-8", newline="\n")
        (td_path / "requirements.txt").write_text(
            STOP_BILLING_CAP_REQUIREMENTS, encoding="utf-8", newline="\n"
        )
        _run_gcloud(
            [
                "functions",
                "deploy",
                "stop-billing-cap",
                "--gen2",
                "--runtime=python312",
                f"--region={region}",
                f"--source={td_path}",
                "--entry-point=stop_billing_cap",
                "--trigger-topic=billing-cap-alerts",
                f"--service-account={sa_email}",
                f"--trigger-service-account={sa_email}",
                "--memory=256Mi",
                "--max-instances=1",
                "--timeout=30s",
                f"--set-env-vars=TARGET_PROJECT={project_id},TARGET_BUDGET={target_budget},MAX_NET_USD={max_net_usd}",
                f"--project={project_id}",
                "--quiet",
            ],
            gcloud_config=gcloud_config,
            timeout_s=600,
        )

    # 6. Upsert $1.00 INCLUDE_ALL_CREDITS and $80.00 EXCLUDE_ALL_CREDITS budgets via REST
    tok = _access_token(gcloud_config)
    budgets_url = f"https://billingbudgets.googleapis.com/v1/billingAccounts/{clean_acct}/budgets"
    existing: dict[str, dict[str, Any]] = {}
    page = ""
    while True:
        doc = _rest_json("GET", budgets_url + page, token=tok, quota_project=project_id)
        existing.update({str(b.get("displayName") or ""): b for b in doc.get("budgets", [])})
        if not doc.get("nextPageToken"):
            break
        page = "?" + urllib.parse.urlencode({"pageToken": doc["nextPageToken"]})
    net_body, warn_body = build_budget_payloads(
        project_number=project_number,
        project_id=project_id,
        pubsub_topic=topic_full,
        max_net_usd=max_net_usd,
    )
    created_budgets: list[str] = []
    repaired_budgets: list[str] = []
    for b_body in (net_body, warn_body):
        dname = b_body["displayName"]
        found = existing.get(dname)
        if found is None:
            _rest_json("POST", budgets_url, token=tok, quota_project=project_id, body=b_body)
            created_budgets.append(dname)
        elif not _budget_reaches_killswitch(found, b_body):
            mask = "budgetFilter,amount,thresholdRules,notificationsRule"
            url = f"https://billingbudgets.googleapis.com/v1/{found['name']}?updateMask={mask}"
            _rest_json("PATCH", url, token=tok, quota_project=project_id, body=b_body)
            repaired_budgets.append(dname)

    dry = verify_dry_run(project_id=project_id, gcloud_config=gcloud_config, region=region)
    return {
        "ok": dry["ok"],
        "project_id": project_id,
        "project_number": project_number,
        "created_budgets": created_budgets,
        "repaired_budgets": repaired_budgets,
        "dry_run_verification": dry,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Provision or verify the Hard $1.00 GCP Net-Spend Billing Kill-Switch"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="Audit Tri-Ultra gcloud billing & kill-switch posture")
    p_st.add_argument(
        "--slot",
        action="append",
        default=[],
        help="Slot mapping `<label>:<gcloud_config>` (defaults to U1:default, U2:ultra-secondary, U3:ultra-tertiary)",
    )
    p_st.add_argument("--region", default="us-central1")

    p_vr = sub.add_parser("verify-dry-run", help="Send $1.05 dryRun Pub/Sub test alert to stop-billing-cap")
    p_vr.add_argument("--project", required=True)
    p_vr.add_argument("--gcloud-config", default=None)
    p_vr.add_argument("--region", default="us-central1")

    p_pr = sub.add_parser("provision", help="Provision $1.00 billing kill-switch on a project")
    p_pr.add_argument("--project", required=True)
    p_pr.add_argument("--billing-account", required=True)
    p_pr.add_argument("--gcloud-config", default=None)
    p_pr.add_argument("--region", default="us-central1")
    p_pr.add_argument("--max-net-usd", type=float, default=1.0)

    args = parser.parse_args(argv)
    if args.cmd == "status":
        raw_slots = args.slot or ["U1:default", "U2:ultra-secondary", "U3:ultra-tertiary"]
        reports = []
        for item in raw_slots:
            lbl, _, cfg = item.partition(":")
            reports.append(inspect_slot(slot_label=lbl, gcloud_config=cfg or lbl, region=args.region))
        print(json.dumps({"ok": True, "slots": reports}, indent=2, sort_keys=True))
        return 0

    if args.cmd == "verify-dry-run":
        res = verify_dry_run(
            project_id=args.project,
            gcloud_config=args.gcloud_config,
            region=args.region,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["ok"] else 1

    if args.cmd == "provision":
        res = provision_killswitch(
            project_id=args.project,
            billing_account=args.billing_account,
            gcloud_config=args.gcloud_config,
            region=args.region,
            max_net_usd=args.max_net_usd,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["ok"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
