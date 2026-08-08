#!/usr/bin/env python3
"""Environment health check.

Run before a demo on an unfamiliar machine: it reports what is ready and what is
missing, in one pass, instead of failing halfway through a live query. Exits
non-zero only if *local* mode is broken -- Bedrock is optional for local use.
"""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OK, WARN, FAIL = "  ok  ", " warn ", " FAIL "


class Report:
    def __init__(self) -> None:
        self.blocking = 0
        self.warnings = 0

    def line(self, status: str, name: str, detail: str = "") -> None:
        print(f"[{status}] {name:<34}{detail}")
        if status == FAIL:
            self.blocking += 1
        elif status == WARN:
            self.warnings += 1


def check_python(report: Report) -> None:
    major, minor = sys.version_info[:2]
    detail = f"{major}.{minor}.{sys.version_info[2]}"
    # 3.13+ currently lags on torch / faiss wheels; 3.12 is the supported target.
    status = OK if (major, minor) == (3, 12) else FAIL
    report.line(status, "Python 3.12", detail + ("" if status == OK else "  (expected 3.12)"))


def check_packages(report: Report) -> None:
    for module, label in [
        ("faiss", "faiss-cpu"),
        ("sentence_transformers", "sentence-transformers"),
        ("rank_bm25", "rank-bm25"),
        ("boto3", "boto3"),
        ("fastapi", "fastapi"),
        ("ollama", "ollama client"),
        ("structlog", "structlog"),
    ]:
        try:
            importlib.import_module(module)
            report.line(OK, label)
        except ImportError:
            report.line(FAIL, label, "missing - run `make bootstrap`")


def check_ollama(report: Report) -> None:
    if shutil.which("ollama") is None:
        report.line(FAIL, "ollama binary", "not on PATH - `brew install ollama`")
        return
    report.line(OK, "ollama binary")
    try:
        result = subprocess.run(
            ["ollama", "list"], capture_output=True, text=True, timeout=15, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        report.line(FAIL, "ollama server", "not reachable - `brew services start ollama`")
        return
    if result.returncode != 0:
        report.line(FAIL, "ollama server", "not reachable - `brew services start ollama`")
        return
    report.line(OK, "ollama server")

    from crm_assistant.config import settings

    model = settings.local_model
    if model.split(":")[0] in result.stdout:
        report.line(OK, f"model {model}")
    else:
        report.line(FAIL, f"model {model}", f"not pulled - `ollama pull {model}`")


def check_index(report: Report) -> None:
    from crm_assistant.config import settings

    if not settings.db_path.exists():
        report.line(WARN, "index", "not built - run `make ingest`")
        return
    import sqlite3

    conn = sqlite3.connect(settings.db_path)
    try:
        chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        customers = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        report.line(OK, "index", f"{chunks} chunks, {customers} customers")
    except sqlite3.Error as exc:
        report.line(WARN, "index", f"unreadable ({exc}) - re-run `make ingest`")
    finally:
        conn.close()


def check_bedrock(report: Report, *, probe: bool = False) -> None:
    """Optional: local mode is required to work without any of this.

    Bedrock problems are warnings, never blocking failures, because the
    assignment requires local mode to run without AWS. `--probe` opts into one
    real 1-token call (~$0.00002) -- the only way to prove model access is
    actually enabled rather than merely that credentials exist.
    """
    from crm_assistant.config import settings
    from crm_assistant.generation.bedrock import BedrockProvider
    from crm_assistant.generation.pricing import UnpricedModelError

    try:
        provider = BedrockProvider()
    except UnpricedModelError as exc:
        report.line(WARN, "bedrock pricing", str(exc).split(".")[0])
        return

    available, detail = provider.health(probe=probe)
    report.line(
        OK if available else WARN,
        f"bedrock {'(live probe)' if probe else '(credentials)'}",
        detail if available else f"{detail} [local mode unaffected]",
    )
    report.line(OK, "bedrock budget", provider.ledger.summary())
    report.line(OK, "bedrock region", f"{settings.aws_region} / {settings.bedrock_model_id}")


def main(argv: list[str] | None = None) -> int:
    probe = "--probe" in (argv or sys.argv[1:])

    print("CRM assistant preflight\n" + "-" * 60)
    report = Report()
    check_python(report)
    check_packages(report)
    print("-" * 60)
    check_ollama(report)
    check_index(report)
    print("-" * 60)
    check_bedrock(report, probe=probe)
    if not probe:
        print("      (run `make bedrock-check` to verify Bedrock with a real call)")
    print("-" * 60)

    if report.blocking:
        print(f"\n{report.blocking} blocking issue(s): local mode will not run.")
        return 1
    print(f"\nLocal mode ready. {report.warnings} warning(s).")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT / "src"))
    raise SystemExit(main())
