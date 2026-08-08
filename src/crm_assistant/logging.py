"""Structured logging.

Emits JSON so every request is machine-inspectable (Part 5 requires being able
to reconstruct how an answer was produced). A redaction processor strips contact
PII and anything credential-shaped before it reaches a log sink, satisfying "do
not log secrets, credentials, or unnecessary sensitive content".

Two properties are load-bearing and are asserted in `tests/test_security.py`:

  * **Redaction is recursive.** An earlier version walked only top-level string
    values, so `log.info("x", row=dict(customer))` wrote a contact email and
    phone number straight to the sink -- the redactor was there and did nothing.
    Nothing in the codebase logged a dict at the time, which is precisely why it
    survived: a control that only works on the shapes currently in use is a
    control that fails the first time someone adds a field.
  * **Tracebacks pass through it.** They are the log content most likely to
    quote a record, so `format_exc_info` runs *before* redaction rather than in
    the renderer, where it would emit the traceback unscrubbed.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog

# Applied to every string value in every log event. Deliberately conservative:
# it is better to over-redact a log line than to leak a customer's phone number.
_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<email>"),
    # Phone numbers only. An earlier, looser version of this pattern also matched
    # ISO-8601 timestamps ("2026-08-07T09:26:31Z"), which corrupted every log
    # line's own timestamp field. Requiring either an international "+" prefix or
    # a long unbroken digit run keeps dates intact.
    (re.compile(r"\+\d[\d\s().-]{7,}\d"), "<phone>"),
    (re.compile(r"(?<![\d.:-])\d{9,}(?![\d.:-])"), "<phone>"),
    # `\w*` rather than a bare word boundary in front of the keyword: `_` is a
    # word character, so `\baccess_key` cannot match inside
    # "aws_secret_access_key" -- the single most likely spelling of the thing
    # this rule exists to catch. Found by scripts/security_check.py.
    (
        re.compile(r"(?i)\b\w*(?:secret|access|api|private)[_-]?key\w*\s*[=:]\s*\S+"),
        "<redacted>",
    ),
    (re.compile(r"(?i)\b(?:password|passwd|token|secret)\s*[=:]\s*\S+"), "<redacted>"),
    (re.compile(r"\bASIA[0-9A-Z]{16}\b|\bAKIA[0-9A-Z]{16}\b"), "<aws-key-id>"),
)

# Keys whose values are dropped wholesale rather than pattern-matched. Matched
# at any depth, so a nested {"customer": {"contact_email": ...}} is caught too.
_SENSITIVE_KEYS = frozenset(
    {
        "contact_email", "phone", "email", "from_email", "to_email",
        "aws_secret_access_key", "aws_access_key_id", "aws_session_token",
        "password", "secret", "token", "authorization", "api_key",
    }
)

# Structures deeper than this are replaced rather than walked. A log event is
# not a place for a deep object graph, and an unbounded walk on a cyclic or
# enormous value would turn logging into a denial of service.
_MAX_DEPTH = 6


def _redact(value: str) -> str:
    for pattern, replacement in _REDACTIONS:
        value = pattern.sub(replacement, value)
    return value


def _scrub(value: Any, depth: int = 0) -> Any:
    """Recursively redact strings inside whatever a caller passed as a value."""
    if depth > _MAX_DEPTH:
        return "<truncated>"
    if isinstance(value, str):
        return _redact(value)
    if isinstance(value, dict):
        return {
            key: (
                "<redacted>"
                if isinstance(key, str) and key.lower() in _SENSITIVE_KEYS
                else _scrub(item, depth + 1)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return type(value)(_scrub(item, depth + 1) for item in value)
    return value


def redact_processor(
    _logger: Any, _name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """structlog processor that scrubs PII and credentials from every event."""
    for key, value in list(event_dict.items()):
        if key.lower() in _SENSITIVE_KEYS:
            event_dict[key] = "<redacted>"
        else:
            event_dict[key] = _scrub(value)
    return event_dict


def configure_logging(level: str = "INFO", *, json_output: bool = True) -> None:
    """Initialise structlog. Safe to call more than once."""
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=level.upper())

    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer()
        if json_output
        else structlog.dev.ConsoleRenderer()
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            # Renders the traceback into a string *before* redaction sees it.
            # Without this processor `log.exception(...)` emitted a bare
            # `"exc_info": true` and threw the traceback away, so every handled
            # error was unreadable. Putting it after `redact_processor` would be
            # worse than leaving it out: the traceback is the log content most
            # likely to quote a customer record, and it would reach the sink
            # unscrubbed.
            structlog.processors.format_exc_info,
            redact_processor,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping()[level.upper()]
        ),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)  # type: ignore[no-any-return]
