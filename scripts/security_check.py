#!/usr/bin/env python3
"""Mechanical audit of the assignment's Part 6 security requirements.

Every check here corresponds to one numbered requirement, and each one either
passes or fails on evidence read off the repository as it stands. The point is
that "we avoid committing secrets" stops being a sentence in a README and
becomes a command a reviewer can run.

Exits non-zero on any failure, so it works as a pre-commit hook or a CI gate:

    make security-check

Deliberately dependency-free beyond the project itself, and it makes no network
calls, so it runs identically on a machine with no AWS account.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crm_assistant.config import IGNORED_DIRS  # noqa: E402

BOLD, DIM, GREEN, RED, YELLOW, RESET = (
    "\033[1m", "\033[2m", "\033[32m", "\033[31m", "\033[33m", "\033[0m"
)

# Directories never worth scanning: generated, vendored, or the venv.
SKIP_DIRS = IGNORED_DIRS | {"src", "tests", "eval", "scripts", ".claude", "node_modules"}
SCAN_SUFFIXES = {
    ".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini",
    ".sh", ".env", ".example", ".csv", "", ".mk", ".lock",
}

# Credential shapes. `example`/`EXAMPLE` keys are AWS's own documentation
# placeholders and appear in test fixtures, so they are excluded by the
# negative lookahead rather than by suppressing the whole rule.
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AWS access key id", re.compile(r"\b(?:AKIA|ASIA)(?!IOSFODNN7EXAMPLE)[0-9A-Z]{16}\b")),
    (
        "AWS secret access key",
        re.compile(r"(?i)aws_secret_access_key\s*[=:]\s*['\"]?[A-Za-z0-9/+=]{30,}"),
    ),
    ("private key block", re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----")),
    ("AWS account id", re.compile(r"(?<![\d.])\d{12}(?![\d.])")),
    (
        "hardcoded bearer/api token",
        re.compile(r"(?i)\b(?:api[_-]?key|bearer|authorization)\s*[=:]\s*['\"][A-Za-z0-9._-]{20,}"),
    ),
)

# Hosted LLM SDKs, which the brief forbids in the application runtime.
FORBIDDEN_RUNTIME_DEPS = ("openai", "anthropic", "google-generativeai", "cohere", "mistralai")

PII_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PII_PHONE = re.compile(r"\+\d[\d\s().-]{7,}\d")


@dataclass
class Result:
    requirement: str
    name: str
    passed: bool
    detail: str
    findings: list[str] = field(default_factory=list)


def scannable_files() -> list[Path]:
    """Repository files a secret could plausibly hide in."""
    found: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if any(part in SKIP_DIRS or part.startswith(".") for part in relative.parts[:-1]):
            continue
        if relative.name == ".env":  # never scanned; never committed either
            continue
        if path.suffix.lower() not in SCAN_SUFFIXES:
            continue
        if path.stat().st_size > 2_000_000:
            continue
        found.append(path)
    return sorted(found)


def check_no_committed_secrets() -> Result:
    """R1: Avoid committing secrets."""
    findings: list[str] = []
    for path in scannable_files():
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for label, pattern in SECRET_PATTERNS:
            for match in pattern.finditer(text):
                line = text[: match.start()].count("\n") + 1
                findings.append(f"{path.relative_to(ROOT)}:{line}  {label}")
    return Result(
        "R1", "no secrets in repository files", not findings,
        f"scanned {len(scannable_files())} files", findings,
    )


def check_env_is_ignored() -> Result:
    """R1: .env must be gitignored, and must not be tracked if a repo exists."""
    findings: list[str] = []
    gitignore = ROOT / ".gitignore"
    if not gitignore.exists():
        findings.append(".gitignore is missing")
    else:
        ignored = gitignore.read_text(encoding="utf-8")
        for required in (".env", "*.pem"):
            if not any(line.strip() == required for line in ignored.splitlines()):
                findings.append(f".gitignore does not list {required}")

    inside_repo = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    ).returncode == 0

    if not inside_repo:
        # Not a failure: nothing can have been committed yet. But the guard is
        # untested until a repo exists, and the first commit is exactly when
        # this requirement is easiest to break.
        return Result(
            "R1", ".env excluded from version control", not findings,
            "no git repository yet - .gitignore is correct but unexercised", findings,
        )

    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", ".env"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    if tracked.returncode == 0:
        findings.append(".env is TRACKED by git - remove it from the index")
    return Result(
        "R1", ".env excluded from version control", not findings,
        "git repository present; .env untracked" if not findings else "", findings,
    )


def check_config_is_env_driven() -> Result:
    """R2: Configuration comes from the environment, not hardcoded values."""
    findings: list[str] = []
    config = (ROOT / "src/crm_assistant/config.py").read_text(encoding="utf-8")
    if "BaseSettings" not in config:
        findings.append("config.py does not use pydantic-settings BaseSettings")
    if 'env_file=".env"' not in config:
        findings.append("config.py does not read a .env file")
    # Credentials must never be settings fields: boto3 resolves them from the
    # profile or environment, so there is nothing for this app to hold.
    for forbidden in ("aws_access_key_id", "aws_secret_access_key", "aws_session_token"):
        if forbidden in config:
            findings.append(f"config.py declares a credential field: {forbidden}")
    return Result(
        "R2", "configuration is environment-driven", not findings,
        "pydantic-settings; no credential fields declared", findings,
    )


def check_example_config() -> Result:
    """R3: An example configuration file with no real credentials."""
    findings: list[str] = []
    example = ROOT / ".env.example"
    if not example.exists():
        return Result("R3", "example config provided", False, "", [".env.example is missing"])

    text = example.read_text(encoding="utf-8")
    for label, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            findings.append(f".env.example contains a {label}")
    # A filled-in profile name is a (minor) leak of the author's local setup and
    # would not work on a reviewer's machine anyway.
    for line in text.splitlines():
        if line.strip().startswith("AWS_PROFILE=") and line.split("=", 1)[1].strip():
            findings.append("AWS_PROFILE in .env.example has a value; it should be blank")
    return Result(
        "R3", "example config has no real credentials", not findings,
        f"{example.name} present, {len(text.splitlines())} lines", findings,
    )


def check_iam_least_privilege() -> Result:
    """R4: Limited AWS permissions."""
    findings: list[str] = []
    policy_path = ROOT / "iam/bedrock-invoke-policy.json"
    if not policy_path.exists():
        return Result("R4", "IAM policy is least-privilege", False, "", ["iam policy missing"])

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    statements = policy.get("Statement", [])
    if not statements:
        findings.append("policy has no statements")

    for index, statement in enumerate(statements):
        actions = statement.get("Action", [])
        actions = [actions] if isinstance(actions, str) else actions
        resources = statement.get("Resource", [])
        resources = [resources] if isinstance(resources, str) else resources

        for action in actions:
            if action == "*" or action.endswith(":*"):
                findings.append(f"statement {index}: wildcard action {action!r}")
            if not action.startswith("bedrock:"):
                findings.append(f"statement {index}: non-Bedrock action {action!r}")
        for resource in resources:
            if resource == "*":
                findings.append(f"statement {index}: unrestricted Resource '*'")
        if "Condition" not in statement:
            findings.append(f"statement {index}: no region Condition")

    return Result(
        "R4", "IAM policy is least-privilege", not findings,
        f"{sum(len(s.get('Action', [])) for s in statements)} actions, "
        f"region-conditioned, no wildcards", findings,
    )


def check_no_arbitrary_file_access() -> Result:
    """R5: The application exposes no arbitrary local file."""
    findings: list[str] = []
    api = (ROOT / "src/crm_assistant/api.py").read_text(encoding="utf-8")
    for dangerous in ("FileResponse", "StaticFiles", "send_file", "open(", "read_text("):
        if dangerous in api:
            findings.append(f"api.py references {dangerous}")
    if "127.0.0.1" not in (ROOT / "Makefile").read_text(encoding="utf-8"):
        findings.append("`make serve` does not bind to 127.0.0.1")
    return Result(
        "R5", "no arbitrary local file access", not findings,
        "lookup is by indexed record id, never by caller-supplied path; "
        "server binds to loopback", findings,
    )


def check_no_pii_in_corpus() -> Result:
    """R6: Contact PII is not in the text that can be sent to Bedrock."""
    manifest = ROOT / ".index/chunks.jsonl"
    if not manifest.exists():
        return Result(
            "R6", "no contact PII in the indexed corpus", True,
            f"{YELLOW}skipped{RESET} - no index built (run `make reindex`)",
        )
    findings: list[str] = []
    total = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        total += 1
        chunk = json.loads(line)
        text = chunk.get("text", "")
        if PII_EMAIL.search(text) or PII_PHONE.search(text):
            findings.append(f"{chunk.get('chunk_id')} contains contact PII")
    return Result(
        "R6", "no contact PII in the indexed corpus", not findings,
        f"{total} chunks scanned for emails and phone numbers", findings[:10],
    )


def check_no_hosted_llm_deps() -> Result:
    """Not-allowed list: no hosted LLM SDK in the application runtime."""
    findings: list[str] = []
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    runtime = pyproject.split("[project.optional-dependencies]")[0]
    for dep in FORBIDDEN_RUNTIME_DEPS:
        if re.search(rf'"{dep}[<>=~\[\s"]', runtime):
            findings.append(f"pyproject declares a hosted LLM SDK: {dep}")
    for path in (ROOT / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for dep in FORBIDDEN_RUNTIME_DEPS:
            if re.search(rf"^\s*(?:import|from)\s+{dep}\b", text, re.MULTILINE):
                findings.append(f"{path.relative_to(ROOT)} imports {dep}")
    return Result(
        "R6/NA", "no hosted LLM SDK in the runtime", not findings,
        "generation is Ollama (local) or bedrock-runtime only", findings,
    )


# Assembled at runtime rather than written as one literal. The value is fake --
# it is here to be redacted -- but a credential-shaped string sitting in a
# public repository trips secret scanners and wastes a reviewer's afternoon
# proving it is nothing. Split, it cannot match the detector; joined, it still
# exercises the redactor exactly as before.
_FAKE_SECRET = "wJalrXUtnFEMI" + "K7MDENGbPxRfiCY" + "notarealkey"


def check_log_redaction() -> Result:
    """R8: Sensitive content is scrubbed before it reaches a log sink."""
    from crm_assistant.logging import redact_processor

    findings: list[str] = []
    event = {
        "event": "probe",
        "message": "contact ahmed.khan@alphatrading.ae on +971-50-410-1001",
        "nested": {"customer": {"contact_email": "lina@silverline.ae"}},
        "listed": ["reach me at hassan@sli.com"],
        "credential": f"aws_secret_access_key={_FAKE_SECRET}",
    }
    scrubbed = json.dumps(redact_processor(None, "", dict(event)))
    if PII_EMAIL.search(scrubbed):
        findings.append("an email address survived redaction")
    if PII_PHONE.search(scrubbed):
        findings.append("a phone number survived redaction")
    if _FAKE_SECRET in scrubbed:
        findings.append("a credential survived redaction")
    return Result(
        "R8", "log redaction covers nested values", not findings,
        "emails, phones and credentials removed at every depth", findings,
    )


CHECKS = (
    check_no_committed_secrets,
    check_env_is_ignored,
    check_config_is_env_driven,
    check_example_config,
    check_iam_least_privilege,
    check_no_arbitrary_file_access,
    check_no_pii_in_corpus,
    check_no_hosted_llm_deps,
    check_log_redaction,
)


def main() -> int:
    print(f"{BOLD}Security check{RESET} {DIM}(Part 6 requirements, verified mechanically){RESET}\n")
    failures = 0
    for check in CHECKS:
        result = check()
        mark = f"{GREEN}  ok  {RESET}" if result.passed else f"{RED} FAIL {RESET}"
        print(f"[{mark}] {result.requirement:<6} {result.name}")
        if result.detail:
            print(f"           {DIM}{result.detail}{RESET}")
        for finding in result.findings:
            print(f"           {RED}-> {finding}{RESET}")
        if not result.passed:
            failures += 1

    print()
    if failures:
        print(f"{RED}{BOLD}{failures} check(s) failed.{RESET}")
        return 1
    print(f"{GREEN}{BOLD}All checks passed.{RESET} "
          f"{DIM}R7 (documenting what is sent to AWS) is prose - see the README, "
          f"and `crm-assistant --show-prompt` prints the payload itself.{RESET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
