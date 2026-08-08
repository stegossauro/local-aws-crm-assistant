"""Detecting when retrieved sources disagree with each other.

The assignment requires the assistant to explain uncertainty when two sources
conflict. The system prompt already asks the model to do that, but a prompt is
not a control: the model only reports a conflict it happens to notice, and a
reader has no way to tell "no conflict was reported" from "a conflict was
missed". So detection runs in code, before generation, and its output is
attached to the answer whether or not the model mentions it.

This is not a general contradiction detector -- that is an open research problem
and would be dishonest to claim. It targets the two disagreements that actually
occur in CRM data, both of which are present in the delivered dataset:

**Quantities.** Different sources give different figures for the same thing.
The delivered corpus plants exactly this: implementation timelines appear as
"2 to 4 weeks" and "3 to 5 weeks" in the two proposals, "4 to 6 weeks" in a
meeting note, an email, and a sales note, and "go-live should happen in 2 weeks"
in two others.

**Names.** The same customer_id is called different things by different systems
-- CUST-018 is "CloudNest Solutions" in the CRM export and "CloudNest Solutions
FZ-LLC" on ticket TKT-007. Mild, but it is the reason an answer can look like it
is about two companies.

Three design choices keep the false-positive rate low enough that a flag means
something:

1. **Ranges that overlap are not a conflict.** "2 to 4 weeks" and "3 to 5 weeks"
   are compatible statements; only disjoint ranges are reported. This is what
   stops the two proposals from being flagged against each other.
2. **Claims are compared within a scope.** A figure attached to one customer is
   compared with that customer's other figures and with company-wide documents
   -- never with a different customer's. Four of the timeline claims above
   belong to four different accounts and contradict nothing.
3. **A conflict needs two sources.** One document listing several figures is a
   table, not a disagreement.

Units are only compared like for like. "1 business day" and "24 hours" are not
converted into each other, because the conversion depends on a working-hours
policy this system does not have -- and a wrong conversion would invent a
conflict rather than find one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from crm_assistant.models import Chunk

# A number or a numeric range, followed by a unit. `business days?` must precede
# `days?` or it would match as the bare-day alternative and lose the qualifier.
_VALUE = re.compile(
    r"(?P<low>\d+(?:\.\d+)?)\s*(?:to|-|–|—|and)\s*(?P<high>\d+(?:\.\d+)?)\s*"
    r"(?P<runit>business days?|working days?|hours?|days?|weeks?|months?|%|percent)"
    r"|(?P<single>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>business days?|working days?|hours?|days?|weeks?|months?|%|percent)",
    re.IGNORECASE,
)

# What a figure is *about*. A closed list: a claim whose topic is not recognised
# is dropped rather than grouped under a guess, because grouping two unrelated
# numbers is exactly how a detector like this starts crying wolf.
_TOPICS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("first response", re.compile(r"\bfirst response\b|\bresponse time\b", re.I)),
    (
        "resolution target",
        re.compile(r"\bresolution (?:target|time)\b|\bresolved? within\b", re.I),
    ),
    (
        "implementation timeline",
        re.compile(
            r"\bimplementation\b|\bdeployments?\b|\bgo-?live\b|\broll-?out\b"
            r"|\blaunch\b|\btimelines?\b|\bprojects? (?:require|take|last)\b"
            r"|\bonboarding\b",
            re.I,
        ),
    ),
    ("uptime", re.compile(r"\buptime\b|\bavailability target\b", re.I)),
    ("data retention", re.compile(r"\bretention\b|\bretained\b", re.I)),
    ("notice period", re.compile(r"\bnotice period\b|\bnotice before\b", re.I)),
    ("discount", re.compile(r"\bdiscounts?\b", re.I)),
    ("payment terms", re.compile(r"\bpayment terms\b|\bnet \d+\b", re.I)),
    ("trial period", re.compile(r"\btrials?\b|\bpilots?\b|\bproof of concept\b", re.I)),
    ("refund window", re.compile(r"\brefunds?\b|\bmoney back\b", re.I)),
)

# Severity level attached to a claim, e.g. the SLA policy stating different
# response times per priority. Two figures with different qualifiers describe
# different things and must never be compared.
_QUALIFIER = re.compile(r"\b(critical|high|medium|low|urgent|standard)\b", re.I)

_SENTENCE = re.compile(r"(?<=[.;!?])\s+")


def _normalise_unit(unit: str) -> str:
    unit = unit.strip().lower().rstrip("s")
    if unit == "percent":
        return "%"
    if unit == "working day":
        return "business day"
    return unit


@dataclass(frozen=True)
class Claim:
    """One quantity found in one source."""

    topic: str
    qualifier: str  # "critical", "high", ... or "" when unqualified
    low: float
    high: float
    unit: str
    ref: str
    scope: str  # customer_id, or "" for company-wide documents
    quote: str

    @property
    def display(self) -> str:
        def fmt(number: float) -> str:
            return str(int(number)) if number.is_integer() else str(number)

        plural = "" if self.unit == "%" or self.high == 1 else "s"
        span = fmt(self.low) if self.low == self.high else f"{fmt(self.low)} to {fmt(self.high)}"
        return f"{span}{'' if self.unit == '%' else ' '}{self.unit}{plural}"

    def overlaps(self, other: Claim) -> bool:
        """Compatible statements. "2 to 4 weeks" does not contradict "3 to 5"."""
        return self.low <= other.high and other.low <= self.high


@dataclass(frozen=True)
class Conflict:
    """A disagreement between two or more retrieved sources."""

    kind: str  # "quantity" | "naming"
    topic: str
    positions: tuple[tuple[str, str], ...]  # (value, ref)
    quotes: tuple[str, ...] = ()

    def describe(self) -> str:
        values = "; ".join(f"{value} {ref}" for value, ref in self.positions)
        return f"sources disagree on {self.topic}: {values}"

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "topic": self.topic,
            "positions": [{"value": v, "ref": r} for v, r in self.positions],
            "quotes": list(self.quotes),
        }


def _heading_context(line: str) -> bool:
    """True for lines like `Critical Issues:` that qualify the bullets below."""
    stripped = line.strip()
    return stripped.endswith(":") and len(stripped) < 80


def extract_claims(chunk: Chunk) -> list[Claim]:
    """Pull (topic, qualifier, value, unit) tuples out of one source's text."""
    claims: list[Claim] = []
    heading = ""
    for line in chunk.text.splitlines():
        if _heading_context(line):
            heading = line
            continue
        for sentence in _SENTENCE.split(line):
            if not sentence.strip():
                continue
            context = f"{sentence} {heading}"
            topic = next(
                (name for name, pattern in _TOPICS if pattern.search(context)), ""
            )
            if not topic:
                continue
            qualifier_match = _QUALIFIER.search(sentence) or _QUALIFIER.search(heading)
            qualifier = qualifier_match.group(1).lower() if qualifier_match else ""

            for match in _VALUE.finditer(sentence):
                if match.group("single") is not None:
                    low = high = float(match.group("single"))
                    unit = match.group("unit")
                else:
                    low = float(match.group("low"))
                    high = float(match.group("high"))
                    unit = match.group("runit")
                claims.append(
                    Claim(
                        topic=topic,
                        qualifier=qualifier,
                        low=low,
                        high=high,
                        unit=_normalise_unit(unit),
                        ref=chunk.citation(),
                        scope=chunk.customer_id,
                        quote=sentence.strip()[:200],
                    )
                )
    return claims


def _quantity_conflicts(chunks: list[Chunk]) -> list[Conflict]:
    """Compare like with like, one account at a time.

    Claims are bucketed by topic, severity qualifier, and unit, then split by
    scope: each customer's figures are checked against that customer's other
    figures and against the company-wide documents, and the company-wide figures
    are checked against each other. Without the per-scope split, three accounts
    that each want a two-week go-live would be reported as one three-way
    disagreement, when in fact none of them contradicts the others.
    """
    grouped: dict[tuple[str, str, str], list[Claim]] = {}
    for chunk in chunks:
        for claim in extract_claims(chunk):
            grouped.setdefault((claim.topic, claim.qualifier, claim.unit), []).append(claim)

    conflicts: list[Conflict] = []
    for (topic, qualifier, _unit), claims in sorted(grouped.items()):
        company_wide = [c for c in claims if not c.scope]
        scopes = sorted({c.scope for c in claims if c.scope})

        # "" is the company-wide bucket, compared only against itself.
        for scope in ["", *scopes]:
            in_scope = (
                company_wide
                if not scope
                else [c for c in claims if c.scope == scope] + company_wide
            )
            disagreeing: dict[tuple[str, str], Claim] = {}
            for i, first in enumerate(in_scope):
                for second in in_scope[i + 1 :]:
                    if first.ref == second.ref:
                        continue  # one document listing several figures is a table
                    if first.overlaps(second):
                        continue
                    disagreeing[(first.display, first.ref)] = first
                    disagreeing[(second.display, second.ref)] = second
            if not disagreeing:
                continue
            label = f"{qualifier} {topic}".strip() if qualifier else topic
            if scope:
                label = f"{label} for {scope}"
            ordered = sorted(disagreeing.values(), key=lambda c: (c.low, c.ref))
            conflicts.append(
                Conflict(
                    kind="quantity",
                    topic=label,
                    positions=tuple((c.display, c.ref) for c in ordered),
                    quotes=tuple(c.quote for c in ordered),
                )
            )
    return conflicts


def _naming_conflicts(chunks: list[Chunk]) -> list[Conflict]:
    """The same customer_id under more than one company name."""
    by_customer: dict[str, dict[str, str]] = {}
    for chunk in chunks:
        if not chunk.customer_id or not chunk.company_name:
            continue
        by_customer.setdefault(chunk.customer_id, {}).setdefault(
            chunk.company_name, chunk.citation()
        )

    return [
        Conflict(
            kind="naming",
            topic=f"the name of {customer_id}",
            positions=tuple(sorted((name, ref) for name, ref in names.items())),
        )
        for customer_id, names in sorted(by_customer.items())
        if len(names) > 1
    ]


def find_conflicts(chunks: list[Chunk]) -> list[Conflict]:
    """Every disagreement detectable across this retrieved set."""
    return _quantity_conflicts(chunks) + _naming_conflicts(chunks)
