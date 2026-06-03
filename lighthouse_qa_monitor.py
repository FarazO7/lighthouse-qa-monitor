"""
lighthouse_qa_monitor.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Week-1 prototype: QA Agent — Nightly Critical Path Monitor

Illustrative only. Not production code.

What this demonstrates:
  1. Mock workflow runner (real version: Playwright in a staging browser)
  2. Failure detection with deduplication (same bug doesn't alert twice)
  3. THE single LLM call: raw error → seller-facing plain English
  4. Slack Block Kit alert payload (webhook POST is stubbed → printed to stdout)
  5. Fallback to template when LLM output leaks technical jargon

Run with:
  pip install openai
  export OPENAI_API_KEY="sk-your-key-here"
  python lighthouse_qa_monitor.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from openai import OpenAI


# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class WorkflowStep:
    step_number: int
    name: str
    action: str  # navigate | click | submit | api_call


@dataclass
class TestResult:
    workflow_name: str
    step: WorkflowStep
    passed: bool
    error_raw: Optional[str] = None
    duration_ms: int = 0


@dataclass
class Alert:
    workflow_name: str
    failed_step: WorkflowStep
    error_raw: str
    affected_sellers: int
    message: str          # LLM-generated, seller-facing plain English
    dedupe_key: str
    fired_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ─────────────────────────────────────────────────────────────────────────────
# WORKFLOW DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

CRITICAL_WORKFLOWS: dict[str, list[WorkflowStep]] = {
    "seller_create_listing": [
        WorkflowStep(1, "Load listings page", "navigate"),
        WorkflowStep(2, "Click 'Add Product'", "click"),
        WorkflowStep(3, "Fill product details form", "submit"),
        WorkflowStep(4, "Upload product image", "api_call"),
        WorkflowStep(5, "Publish listing", "api_call"),
    ],
    "seller_payout_withdrawal": [
        WorkflowStep(1, "Load payouts dashboard", "navigate"),
        WorkflowStep(2, "Click 'Withdraw'", "click"),
        WorkflowStep(3, "Submit withdrawal request", "api_call"),  # ← injected failure
        WorkflowStep(4, "Verify confirmation email queued", "api_call"),
        WorkflowStep(5, "Verify balance updated", "api_call"),
    ],
    "seller_order_confirmation": [
        WorkflowStep(1, "Load orders page", "navigate"),
        WorkflowStep(2, "Open pending order", "click"),
        WorkflowStep(3, "Confirm order", "api_call"),
        WorkflowStep(4, "Verify buyer notification queued", "api_call"),
    ],
}

# Real version: queried live from the transaction DB at run time.
SELLER_IMPACT_ESTIMATES: dict[str, int] = {
    "seller_create_listing": 142,
    "seller_payout_withdrawal": 87,
    "seller_order_confirmation": 203,
}

# Simulates the dedupe store. Real version: a DB column checked before firing.
ALREADY_ALERTED: dict[str, str] = {}


# ─────────────────────────────────────────────────────────────────────────────
# MOCK WORKFLOW RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_workflow(name: str, steps: list[WorkflowStep]) -> list[TestResult]:
    """
    Simulates running a seller workflow. Stops at first failure.
    Real version: Playwright navigates a headless browser against staging.
    """
    results: list[TestResult] = []

    for step in steps:
        # Injected failure: payout withdrawal fails at step 3
        is_injected_failure = (
            name == "seller_payout_withdrawal" and step.step_number == 3
        )

        if is_injected_failure:
            results.append(TestResult(
                workflow_name=name,
                step=step,
                passed=False,
                error_raw=(
                    "HTTP 502 Bad Gateway — POST /api/payouts timed out after "
                    "8234ms; response body: null"
                ),
                duration_ms=8234,
            ))
            break  # Stop on first failure

        results.append(TestResult(
            workflow_name=name,
            step=step,
            passed=True,
            duration_ms=330,
        ))

    return results


# ─────────────────────────────────────────────────────────────────────────────
# DEDUPLICATION
# The most operationally important logic in this file.
# Without it: ops team gets the same alert every night for the same unfixed bug.
# ─────────────────────────────────────────────────────────────────────────────

def normalize_error(error_raw: str) -> str:
    """Strip timing values and IDs so the same failure always hashes the same."""
    normalized = re.sub(r"\d+ms", "Nms", error_raw)
    normalized = re.sub(r"\b[0-9a-f]{8,}\b", "REDACTED", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", "TIMESTAMP", normalized)
    return normalized.strip()


def make_dedupe_key(workflow_name: str, step: WorkflowStep, error_raw: str) -> str:
    fingerprint = f"{workflow_name}:{step.step_number}:{normalize_error(error_raw)}"
    return hashlib.md5(fingerprint.encode()).hexdigest()[:12]


def is_duplicate(dedupe_key: str) -> bool:
    return dedupe_key in ALREADY_ALERTED


# ─────────────────────────────────────────────────────────────────────────────
# LLM CALL — THE ONLY ONE IN THIS SYSTEM
#
# Uses OpenAI GPT-4o. Everything else is plain deterministic Python.
# The LLM does one thing: translate a raw error into plain English a
# non-technical ops team member can read and act on in 30 seconds.
# ─────────────────────────────────────────────────────────────────────────────

JARGON_FLAGS = re.compile(
    r"/api/|HTTP\s?\d{3}|\b(502|503|404|null|timeout|POST |GET |PUT |DELETE )\b",
    re.IGNORECASE,
)

WORKFLOW_PLAIN_NAMES = {
    "seller_create_listing": "create a new product listing",
    "seller_payout_withdrawal": "withdraw their earnings",
    "seller_order_confirmation": "confirm a pending order",
}


def generate_seller_description(result: TestResult, affected_sellers: int) -> str:
    """
    Calls OpenAI GPT-4o to generate a seller-facing alert message.
    Falls back to a safe template if the output contains technical jargon.
    """
    client = OpenAI()  # reads OPENAI_API_KEY from environment automatically

    prompt = f"""You are the QA monitoring agent for an online marketplace. A nightly \
automated test detected a failure in a critical seller workflow.

Your job: write 2-3 sentences describing this failure FROM A SELLER'S PERSPECTIVE \
for a non-technical ops team member who needs to act on it immediately.

ABSOLUTE RULES (no exceptions):
1. Describe what the SELLER experiences — not what the system or server does
2. Zero technical terms. No HTTP status codes. No API paths. No error messages. \
No "502", "503", "null", "timeout", "/api/". None of it.
3. Include the exact number of affected sellers: {affected_sellers}
4. Name specifically what the seller was trying to do and exactly where they get stuck
5. 2-3 sentences maximum. Plain, direct language. No corporate filler.

Failure data:
- Workflow: {result.workflow_name.replace("_", " ")}
- Failed at: {result.step.name} (step {result.step.step_number} of the workflow)
- Raw technical error (DO NOT reproduce this): {result.error_raw}

Respond with ONLY the 2-3 sentence seller-facing description. No preamble."""

    response = client.chat.completions.create(
        model="gpt-4o",
        max_tokens=200,
        messages=[
            {
                "role": "system",
                "content": "You translate technical errors into plain English for non-technical teams.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
    )

    description = response.choices[0].message.content.strip()

    # Quality check: did technical jargon leak through?
    if JARGON_FLAGS.search(description):
        print(f"    ⚠  LLM output failed jargon check. Falling back to template.")
        print(f"    Bad output: \"{description}\"")
        return _template_fallback(result, affected_sellers)

    return description


def _template_fallback(result: TestResult, affected_sellers: int) -> str:
    """
    Safe fallback when LLM output fails quality checks.
    Worse than a good LLM output. Never embarrassing. Always correct.
    """
    action = WORKFLOW_PLAIN_NAMES.get(result.workflow_name, "complete an action")
    return (
        f"Sellers trying to {action} are hitting an error at step "
        f"{result.step.step_number} and cannot proceed. "
        f"This affects an estimated {affected_sellers} sellers. "
        f"The ops team should investigate before the morning rush."
    )


# ─────────────────────────────────────────────────────────────────────────────
# SLACK ALERT BUILDER
# Real version: POST to Slack Incoming Webhook URL.
# Here: printed to stdout so you can see the full structure.
# ─────────────────────────────────────────────────────────────────────────────

def build_and_send_alert(
    result: TestResult,
    seller_count: int,
    description: str,
) -> Optional[Alert]:
    dedupe_key = make_dedupe_key(result.workflow_name, result.step, result.error_raw or "")

    if is_duplicate(dedupe_key):
        print(
            f"    ⏭  Suppressed duplicate: key {dedupe_key} already alerted. "
            f"Ops team has not yet acknowledged."
        )
        return None

    alert = Alert(
        workflow_name=result.workflow_name,
        failed_step=result.step,
        error_raw=result.error_raw or "",
        affected_sellers=seller_count,
        message=description,
        dedupe_key=dedupe_key,
    )

    ALREADY_ALERTED[dedupe_key] = alert.fired_at

    slack_payload = {
        "blocks": [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": (
                        f"🔴 Critical Failure: "
                        f"{result.workflow_name.replace('_', ' ').title()}"
                    ),
                },
            },
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"*What sellers experience:*\n{description}",
                },
            },
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Sellers affected:*\n{seller_count}"},
                    {
                        "type": "mrkdwn",
                        "text": f"*Failed at:*\nStep {result.step.step_number} — {result.step.name}",
                    },
                    {"type": "mrkdwn", "text": f"*Detected:*\n{alert.fired_at}"},
                    {"type": "mrkdwn", "text": f"*Dedupe key:*\n`{dedupe_key}`"},
                ],
            },
            {
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "✅ Acknowledged"},
                        "style": "primary",
                        "value": f"ack:{dedupe_key}",
                    },
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "🚫 False Positive"},
                        "value": f"fp:{dedupe_key}",
                    },
                ],
            },
        ]
    }

    print("\n" + "━" * 64)
    print("SLACK ALERT  [stubbed — would POST to Incoming Webhook in production]")
    print("━" * 64)
    print(json.dumps(slack_payload, indent=2))

    return alert


# ─────────────────────────────────────────────────────────────────────────────
# MAIN: NIGHTLY MONITOR LOOP
# ─────────────────────────────────────────────────────────────────────────────

def run_nightly_monitor() -> None:
    ts = datetime.now(timezone.utc).isoformat()
    separator = "━" * 64

    print(f"\n{separator}")
    print(f"  Lighthouse QA — Nightly Critical Path Monitor")
    print(f"  Started: {ts}")
    print(separator)
    print()

    failures: list[tuple[str, TestResult]] = []

    for workflow_name, steps in CRITICAL_WORKFLOWS.items():
        print(f"  Testing: {workflow_name} ({len(steps)} steps)...")
        results = run_workflow(workflow_name, steps)

        failed = [r for r in results if not r.passed]
        passed_results = [r for r in results if r.passed]

        if failed:
            for r in failed:
                print(f"    ❌ Step {r.step.step_number} FAILED ({r.duration_ms}ms): {r.error_raw}")
            failures.extend((workflow_name, r) for r in failed)
        else:
            total_ms = sum(r.duration_ms for r in passed_results)
            print(f"    ✅ All {len(steps)} steps passed ({total_ms}ms total)")

    if not failures:
        print(f"\n  ✅ All critical paths healthy. No alerts fired.\n{separator}\n")
        return

    print(f"\n  ⚠  {len(failures)} failure(s) detected. Processing alerts...\n")

    alerts_fired: list[Alert] = []
    alerts_suppressed = 0

    for workflow_name, result in failures:
        seller_count = SELLER_IMPACT_ESTIMATES.get(workflow_name, 0)

        print(f"  Processing: {workflow_name} step {result.step.step_number}")
        print(f"  Calling LLM to generate seller-facing description...")

        description = generate_seller_description(result, seller_count)
        print(f"  ✓ Description: \"{description}\"")

        alert = build_and_send_alert(result, seller_count, description)

        if alert:
            alerts_fired.append(alert)
        else:
            alerts_suppressed += 1

    print(f"\n{separator}")
    print(
        f"  Monitor complete: "
        f"{len(alerts_fired)} alert(s) fired, "
        f"{alerts_suppressed} suppressed (duplicate)."
    )
    print(separator + "\n")


if __name__ == "__main__":
    run_nightly_monitor()
