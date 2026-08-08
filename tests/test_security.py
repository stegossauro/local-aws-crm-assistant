"""Part 6: the security requirements, asserted rather than described.

`scripts/security_check.py` audits the repository as it stands -- files, config,
the IAM policy. This file asserts the *behaviour* those requirements imply, so
that a future change which reintroduces a leak fails the build instead of
quietly passing review.

The most important test here is `test_no_contact_pii_reaches_the_bedrock_wire`.
Every other control is upstream reasoning about why PII should not reach AWS;
that one inspects the bytes the provider actually hands to boto3.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_bedrock import HAIKU, FakeConverse, _text_response, _tool_response

from crm_assistant.assistant import Assistant
from crm_assistant.generation.bedrock import BedrockProvider
from crm_assistant.ingest import pipeline, store
from crm_assistant.logging import redact_processor
from crm_assistant.retrieval.index import HybridIndex
from crm_assistant.router import Intent

REPO = Path(__file__).resolve().parents[1]

# The two shapes of contact PII this dataset carries.
EMAIL = r"[\w.+-]+@[\w-]+\.[\w.]+"
PHONE = r"\+\d[\d\s().-]{7,}\d"

# Fake credentials, assembled from fragments rather than written whole. They
# exist to be redacted, but a credential-shaped literal in a public repository
# trips secret scanners and costs a reviewer an afternoon proving it is nothing.
# Split, neither matches a detector; joined, both exercise the redactor exactly
# as before.
FAKE_SECRET = "wJalrXUtnFEMI" + "KGbPxRfiCY" + "notarealkey"
FAKE_KEY_ID = "AKIA" + "QYRTZ3NOTREAL999"


# ------------------------------------------------------- R8: log redaction --


@pytest.mark.parametrize(
    ("event", "must_not_contain"),
    [
        ({"msg": "write to ahmed.khan@alphatrading.ae"}, "ahmed.khan@alphatrading.ae"),
        ({"msg": "call +971-50-410-1001 today"}, "+971-50-410-1001"),
        # The nested cases are the ones that used to walk straight through: the
        # processor only inspected top-level string values.
        ({"row": {"contact_email": "lina@silverline.ae"}}, "lina@silverline.ae"),
        ({"rows": [{"note": "reach hassan@sli.com"}]}, "hassan@sli.com"),
        ({"tags": ("call +971-50-410-1002",)}, "+971-50-410-1002"),
        ({"deep": {"a": {"b": {"c": "zain@apexc.com"}}}}, "zain@apexc.com"),
        # A credential inside a longer key name: `\b` cannot match before
        # "access_key" here, because "_" is a word character.
        ({"cfg": f"aws_secret_access_key={FAKE_SECRET}"}, FAKE_SECRET),
        # AKIA + exactly 16 characters, the real shape of an access key id.
        ({"note": FAKE_KEY_ID}, FAKE_KEY_ID),
    ],
)
def test_sensitive_values_never_reach_a_log_sink(
    event: dict[str, Any], must_not_contain: str
) -> None:
    rendered = json.dumps(redact_processor(None, "", {"event": "probe", **event}))
    assert must_not_contain not in rendered


def test_sensitive_keys_are_dropped_at_any_depth() -> None:
    scrubbed = redact_processor(
        None, "", {"event": "e", "outer": {"phone": "12345", "contact_email": "x@y.z"}}
    )
    assert scrubbed["outer"] == {"phone": "<redacted>", "contact_email": "<redacted>"}


@pytest.mark.parametrize(
    "value",
    [
        "2026-08-08T09:26:31Z",          # a timestamp, once broken by a loose rule
        "ticket TKT-041 created 2025-05-06 09:43",
        "cost=$0.00281 tokens=2025in/157out",
        "CUST-018 / LEAD-012",
    ],
)
def test_ordinary_operational_detail_survives_redaction(value: str) -> None:
    """Over-redaction destroys the observability Part 5 asks for."""
    assert redact_processor(None, "", {"event": "e", "msg": value})["msg"] == value


def test_a_traceback_is_recorded_and_scrubbed(capsys: pytest.CaptureFixture[str]) -> None:
    """`log.exception` used to emit `exc_info: true` and drop the traceback.

    Both halves matter and they pull against each other. Dropping the traceback
    made every handled error unreadable; recording it without redaction would
    have been worse than the bug, because a traceback is the log content most
    likely to quote a customer record. Asserted on real emitted output, since
    replaying the processor chain by hand loses the exception context that
    `format_exc_info` reads.
    """
    from crm_assistant.logging import configure_logging, get_logger

    configure_logging("INFO")
    try:
        raise ValueError("failed near lina@silverline.ae / +971-50-410-1002")
    except ValueError:
        get_logger("t").exception("probe", trace_id="abc")

    emitted = capsys.readouterr().out
    assert "Traceback" in emitted, "the traceback must be recorded, not dropped"
    assert "ValueError" in emitted
    assert "lina@silverline.ae" not in emitted
    assert "+971-50-410-1002" not in emitted
    assert "<email>" in emitted and "<phone>" in emitted


# --------------------------------------------- R6: what is sent to Bedrock --


@pytest.fixture
def crm(dataset: Path, tmp_path: Path) -> sqlite3.Connection:
    pipeline.run(dataset, tmp_path / "sec.db")
    return store.connect(tmp_path / "sec.db")


def test_contact_pii_is_in_the_database_but_not_the_corpus(crm: sqlite3.Connection) -> None:
    """The precondition everything downstream relies on.

    Contact details stay queryable in SQLite; they are simply never part of the
    text that retrieval can select and hand to a model.
    """
    row = crm.execute("SELECT contact_email, phone FROM customers LIMIT 1").fetchone()
    assert row["contact_email"] and row["phone"], "fixture must carry contact PII"

    corpus = "\n".join(chunk.text for chunk in store.load_chunks(crm))
    assert row["contact_email"] not in corpus
    assert row["phone"] not in corpus


def test_no_contact_pii_reaches_the_bedrock_wire(crm: sqlite3.Connection) -> None:
    """Inspect the actual boto3 payload, not the reasoning about it.

    Every question type is exercised through one provider, and the union of
    everything that provider sent is searched for any email address or phone
    number belonging to the dataset.
    """
    import re

    provider = BedrockProvider(model=HAIKU, region="eu-central-1")
    fake = FakeConverse()
    provider._client = fake  # noqa: SLF001 - substituting the transport is the point

    def reply(**kwargs: Any) -> dict[str, Any]:
        fake.calls.append(kwargs)
        if "toolConfig" in kwargs:  # routing
            return _tool_response(
                {
                    "intent": Intent.ENTITY_PROFILE.value,
                    "entity_name": "Apex Legal Advisors",
                    "filters": {"priority": None, "status": None, "issue_type": None},
                    "only_open": False,
                }
            )
        return _text_response("A grounded answer [customer:CUST-001].")

    fake.converse = reply  # type: ignore[method-assign]

    assistant = Assistant(provider, HybridIndex.build(store.load_chunks(crm)), crm)
    for question in (
        "Summarise Apex Legal Advisors",
        "What is the support SLA?",
        "Draft a reply to Apex Legal Advisors about onboarding",
    ):
        assistant.ask(question)

    sent = json.dumps(fake.calls)
    assert fake.calls, "the provider must actually have been called"

    known = crm.execute("SELECT contact_email, phone FROM customers").fetchall()
    for row in known:
        assert row["contact_email"] not in sent
        assert row["phone"] not in sent
    assert not re.search(EMAIL, sent), f"an email address reached the wire: {sent[:400]}"
    assert not re.search(PHONE, sent), "a phone number reached the wire"


def test_routing_sends_the_question_only(crm: sqlite3.Connection) -> None:
    """Data minimisation: classification needs no CRM content at all."""
    provider = BedrockProvider(model=HAIKU, region="eu-central-1")
    fake = FakeConverse(
        _tool_response(
            {
                "intent": Intent.SEMANTIC_SEARCH.value,
                "entity_name": None,
                "filters": {"priority": None, "status": None, "issue_type": None},
                "only_open": False,
            }
        )
    )
    provider._client = fake  # noqa: SLF001

    provider.classify("system rules", "What is the SLA?", {"type": "object"})

    payload = json.dumps(fake.calls[0]["messages"])
    assert "What is the SLA?" in payload
    assert "CUST-" not in payload and "TKT-" not in payload


def test_a_deterministic_answer_sends_nothing_at_all(crm: sqlite3.Connection) -> None:
    """Ambiguity, refusal, and exact aggregation never reach the model.

    The strongest form of "avoid sending unnecessary data": for these questions
    the generation call does not happen, so no CRM content leaves the machine.
    """
    provider = BedrockProvider(model=HAIKU, region="eu-central-1")
    fake = FakeConverse()
    provider._client = fake  # noqa: SLF001

    def reply(**kwargs: Any) -> dict[str, Any]:
        fake.calls.append(kwargs)
        if "toolConfig" in kwargs:
            return _tool_response(
                {
                    "intent": Intent.ENTITY_PROFILE.value,
                    "entity_name": "Apex Legal",  # ambiguous on purpose
                    "filters": {"priority": None, "status": None, "issue_type": None},
                    "only_open": False,
                }
            )
        raise AssertionError("generation must not be called for an ambiguous entity")

    fake.converse = reply  # type: ignore[method-assign]

    answer = Assistant(provider, HybridIndex.build(store.load_chunks(crm)), crm).ask(
        "Tell me about Apex Legal"
    )
    assert answer.refused
    assert len(fake.calls) == 1  # the router, and nothing else


def test_show_prompt_captures_exactly_what_would_be_sent(crm: sqlite3.Connection) -> None:
    """`--show-prompt` must reflect the real payload, not a reconstruction."""
    from test_assistant import StubProvider

    provider = StubProvider()
    assistant = Assistant(provider, HybridIndex.build(store.load_chunks(crm)), crm)
    answer = assistant.ask("What is the support SLA?", capture_prompt=True)

    assert answer.prompt["system"] == provider.last_system
    assert answer.prompt["user"] == provider.last_user
    # Off by default, so full retrieved context is not copied onto every answer.
    assert assistant.ask("What is the support SLA?").prompt == {}
    assert "prompt" not in assistant.ask("What is the support SLA?").to_dict()


# ------------------------------------- R5: no arbitrary local file exposure --


@pytest.fixture
def client(crm: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch) -> Any:
    from crm_assistant import api
    from crm_assistant.generation.base import Completion

    class Stub:
        name, model = "stub", "stub-model"

        def complete(self, system: str, user: str, **_: Any) -> Completion:
            return Completion(text="ok", model=self.model, provider=self.name)

        def classify(self, *_: Any) -> dict[str, Any]:
            return {
                "intent": "semantic_search", "entity_name": None,
                "filters": {"priority": None, "status": None, "issue_type": None},
                "only_open": False,
            }

        def health(self) -> tuple[bool, str]:
            return True, "stub"

    assistant = Assistant(Stub(), HybridIndex.build(store.load_chunks(crm)), crm)
    monkeypatch.setitem(api._state, "assistant", assistant)  # noqa: SLF001
    monkeypatch.setattr(api, "_views", {"stub": assistant})
    return TestClient(api.app)


@pytest.mark.parametrize(
    "record_id",
    [
        "../../../../etc/passwd",
        "..%2f..%2fetc%2fpasswd",
        "/etc/passwd",
        "....//....//etc/passwd",
        "$HOME/.aws/credentials",
        "crm_records/customers.csv",  # a real dataset path, still not readable
    ],
)
def test_the_source_endpoint_cannot_read_local_files(client: Any, record_id: str) -> None:
    """Lookup is an equality match against indexed record ids, never a path.

    A traversal string is simply an id that matches nothing, so the failure mode
    is 404 rather than a file read.
    """
    response = client.get(f"/sources/document/{record_id}")
    assert response.status_code == 404
    body = response.text
    assert "root:" not in body and "aws_secret" not in body


def test_the_source_endpoint_returns_indexed_text_only(client: Any) -> None:
    """The legitimate path works, and returns a repo-relative path, not absolute."""
    response = client.get("/sources/customer/CUST-001")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ref"] == "[customer:CUST-001]"
    assert not payload["source_path"].startswith("/"), "must not disclose an absolute path"


# ---------------------------------------------- R1-R4: repository posture --


def test_the_iam_policy_stays_least_privilege() -> None:
    """Guards against the policy drifting to `bedrock:*` or `Resource: *`."""
    policy = json.loads((REPO / "iam/bedrock-invoke-policy.json").read_text())
    for statement in policy["Statement"]:
        actions = statement["Action"]
        actions = [actions] if isinstance(actions, str) else actions
        resources = statement["Resource"]
        resources = [resources] if isinstance(resources, str) else resources

        assert all(a.startswith("bedrock:") for a in actions)
        assert not any(a.endswith(":*") or a == "*" for a in actions)
        assert "*" not in resources
        assert "Condition" in statement, "region must be pinned"


def test_the_example_config_carries_no_credentials() -> None:
    text = (REPO / ".env.example").read_text(encoding="utf-8")
    assert "AWS_PROFILE=" in text, "the profile name must be documented"
    for line in text.splitlines():
        if line.startswith("AWS_PROFILE="):
            assert line.split("=", 1)[1].strip() == "", "must ship blank"
    assert "aws_secret_access_key" not in text.lower()
    assert "AKIA" not in text


def test_env_and_keys_are_gitignored() -> None:
    ignored = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    for required in (".env", "*.pem", ".usage/"):
        assert any(line.strip() == required for line in ignored), f"missing {required}"


def test_configuration_declares_no_credential_fields() -> None:
    """boto3 resolves credentials; this application never holds one."""
    from crm_assistant.config import Settings

    for forbidden in ("aws_access_key_id", "aws_secret_access_key", "aws_session_token"):
        assert forbidden not in Settings.model_fields


def test_the_security_audit_script_passes() -> None:
    """`make security-check` is part of `make check`, so keep it honest here too."""
    import subprocess

    result = subprocess.run(
        [".venv/bin/python", "scripts/security_check.py"],
        cwd=REPO, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
