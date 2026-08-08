"""The assistant: route -> resolve -> retrieve -> generate -> cite.

Every mode (local, and later Bedrock) runs this exact orchestration; only the
LLMProvider differs. Behaviours the assignment requires -- grounding, source
tracking, refusal, ambiguity handling -- live here rather than in a prompt,
because a prompt can be talked out of them and code cannot.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from crm_assistant import safety
from crm_assistant.config import settings
from crm_assistant.conflicts import Conflict, find_conflicts
from crm_assistant.generation.base import GenerationError, LLMProvider
from crm_assistant.generation.prompts import (
    OUT_OF_SCOPE_MESSAGE,
    ambiguity_message,
    build_answer_prompt,
    build_email_prompt,
    conflict_notice,
    injection_notice,
    not_found_message,
)
from crm_assistant.ingest import store
from crm_assistant.ingest.entities import EntityRegistry
from crm_assistant.logging import get_logger
from crm_assistant.models import (
    Chunk,
    Customer,
    Lead,
    ResolutionStatus,
    SourceType,
)
from crm_assistant.retrieval import (
    HybridIndex,
    RetrievalResult,
    aggregate_tickets,
    entity_profile,
    semantic_search,
)
from crm_assistant.router import Intent, Route, route

log = get_logger(__name__)


@dataclass
class Source:
    """One citable source shown alongside an answer."""

    ref: str
    source_type: str
    record_id: str
    origin: str
    title: str = ""
    excerpt: str = ""

    @classmethod
    def from_chunk(cls, chunk: Chunk, excerpt_chars: int = 240) -> Source:
        text = chunk.text.strip().replace("\n", " ")
        return cls(
            ref=chunk.citation(),
            source_type=str(chunk.source_type),
            record_id=chunk.record_id,
            origin=chunk.source_path,
            title=chunk.title,
            excerpt=text[:excerpt_chars] + ("..." if len(text) > excerpt_chars else ""),
        )


# Any bracketed span. Which of them are citation *attempts* is decided by
# `_is_citation_attempt` rather than by the pattern, because the alternative --
# a pattern precise enough to match only real citations -- is what left three
# separate notations silently unvalidated.
_BRACKET = re.compile(r"\[([^\[\]]+)\]")

# A positional reference to the `id` attribute of a <source> element: "3",
# "source:3", "Source 3", "#3". The context block numbers the sources, so the
# model is quoting a label the prompt gave it.
_POSITIONAL = re.compile(r"(?:sources?\s*)?[:#]?\s*(\d{1,2})\s*$", re.IGNORECASE)

# What a citation's type prefix looks like: a lowercase SourceType, nothing
# else. Requiring the case is what separates "[document:Proposal Title: CRM
# Deployment Proposal]" -- a real citation whose *title* contains a colon --
# from "[PLACEHOLDER: Your name]", which is an email draft doing its job.
# Accepting any colon reported three placeholders per draft as fabricated
# citations, on both models, until the evaluation caught it.
_TYPE_PREFIX = re.compile(r"^[a-z][a-z_]{2,20}$")


def _resolve_piece(
    piece: str, valid: set[str], sources: list[Source], default_type: str
) -> str | None:
    """One comma-separated fragment of a bracket, resolved to a retrieved ref."""
    if (direct := f"[{piece}]") in valid:
        return direct
    if (position := _POSITIONAL.fullmatch(piece)) is not None:
        index = int(position.group(1))
        return sources[index - 1].ref if 1 <= index <= len(sources) else None
    # "[ticket:TKT-007, TKT-057]" -- the second fragment inherits the type.
    if default_type and (inherited := f"[{default_type}:{piece}]") in valid:
        return inherited
    return None


def _resolve_citation(
    body: str, valid: set[str], sources: list[Source]
) -> list[str] | None:
    """Every reference inside one bracket, or None if any part does not resolve.

    Models name a retrieved source in at least five ways, and every one of them
    appeared in real output during evaluation:

        [ticket:TKT-041]                  the documented form
        [ticket:TKT-007, ticket:TKT-057]  grouped
        [3]                               the <source id> the prompt supplied
        [1, 2]                            grouped positional
        [source:2]                        the id with an invented type prefix

    Before this resolver, the last three either silently validated nothing --
    an answer citing only "[1, 2]" passed grounding with zero claims checked --
    or were reported as fabrications on answers that were correctly grounded.
    Both failures teach a reader to ignore the warning, which costs more than
    the check is worth.

    All-or-nothing per bracket: a partially resolvable group stays unresolved
    and is still reported, so a document title containing a comma cannot be
    split into two phantom references.
    """
    if (whole := f"[{body}]") in valid:
        return [whole]
    default_type = body.split(":", 1)[0].strip() if ":" in body else ""
    resolved: list[str] = []
    for raw in body.split(","):
        piece = raw.strip()
        if not piece:
            return None
        if (found := _resolve_piece(piece, valid, sources, default_type)) is None:
            return None
        resolved.append(found)
    return resolved or None


def _is_citation_attempt(body: str) -> bool:
    """Whether an unresolved bracket should be reported rather than ignored.

    The cost of getting this wrong runs both ways: too narrow and a fabricated
    reference goes unreported, too broad and every `[PLACEHOLDER]` in an email
    draft is announced as a possible fabrication until the reader stops reading
    the warnings.
    """
    first = body.split(",", 1)[0].strip()
    if _POSITIONAL.fullmatch(first):
        return True
    prefix, separator, _ = body.partition(":")
    return bool(separator) and bool(_TYPE_PREFIX.match(prefix.strip()))


@dataclass
class Answer:
    """Answer plus everything needed to explain how it was produced."""

    question: str
    text: str
    sources: list[Source] = field(default_factory=list)
    mode: str = "local"
    model: str = ""
    intent: str = ""
    trace_id: str = ""
    # True when the system declined to answer (no data, ambiguous, out of scope)
    # rather than producing a grounded answer.
    refused: bool = False
    exact: bool = False
    latency_ms: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    notes: list[str] = field(default_factory=list)
    # Citations the model wrote that do not correspond to any retrieved source.
    # Non-empty means part of the answer is ungrounded.
    invalid_citations: list[str] = field(default_factory=list)
    # Which of the retrieved sources the answer actually cited, and the distinct
    # source types behind them. Together these are the evidence that a
    # multi-source question was answered by synthesis rather than by quoting the
    # first passage retrieved.
    cited_refs: list[str] = field(default_factory=list)
    source_types: list[str] = field(default_factory=list)
    # Disagreements found between the retrieved sources, detected in code before
    # generation. Present on the answer whether or not the model mentions them.
    conflicts: list[Conflict] = field(default_factory=list)
    # Retrieved sources whose text tries to issue instructions. Contained and
    # reported, never obeyed and never silently dropped.
    flagged_sources: list[str] = field(default_factory=list)
    # The exact system and user messages handed to the provider, captured only
    # when the caller asks (`--show-prompt`). Off by default: this is the full
    # retrieved context, and copying it onto every answer would put CRM text
    # into API responses and log sinks that do not need it.
    prompt: dict[str, str] = field(default_factory=dict)
    # Set when a dependency failed rather than the data being insufficient.
    # Distinguishing the two matters: "the CRM does not say" is an answer, while
    # "Bedrock is unreachable" is an outage, and only the second is worth
    # retrying elsewhere. This is what --fallback-local keys on.
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.text,
            "sources": [s.__dict__ for s in self.sources],
            "mode": self.mode,
            "model": self.model,
            "intent": self.intent,
            "trace_id": self.trace_id,
            "refused": self.refused,
            "exact": self.exact,
            "invalid_citations": self.invalid_citations,
            "cited_refs": self.cited_refs,
            "source_types": self.source_types,
            "conflicts": [c.as_dict() for c in self.conflicts],
            "flagged_sources": self.flagged_sources,
            "error": self.error,
            # Only present when explicitly captured; see Answer.prompt.
            **({"prompt": self.prompt} if self.prompt else {}),
            "timings_ms": {
                "total": round(self.latency_ms, 1),
                "retrieval": round(self.retrieval_ms, 1),
                "generation": round(self.generation_ms, 1),
            },
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            },
            "notes": self.notes,
        }


class Assistant:
    """Owns the index, the database, and the entity registry for a session."""

    def __init__(
        self,
        provider: LLMProvider,
        index: HybridIndex,
        conn: sqlite3.Connection,
        registry: EntityRegistry | None = None,
        db_lock: threading.Lock | None = None,
    ):
        self.provider = provider
        self.index = index
        self.conn = conn
        # The API serves synchronous endpoints from a worker threadpool, so one
        # SQLite connection is shared across threads (see store.connect). Reads
        # are short and read-only; a single lock is sufficient and cheap.
        self.db_lock = db_lock if db_lock is not None else threading.Lock()
        self.registry = registry if registry is not None else self._load_registry(conn)

    @staticmethod
    def _load_registry(conn: sqlite3.Connection) -> EntityRegistry:
        customers = [Customer(**dict(r)) for r in conn.execute("SELECT * FROM customers")]
        leads = [Lead(**dict(r)) for r in conn.execute("SELECT * FROM leads")]
        return EntityRegistry.build(customers, leads)

    @classmethod
    def create(cls, provider: LLMProvider) -> Assistant:
        """Load a ready-to-query assistant from the on-disk index."""
        return cls(provider, HybridIndex.load(), store.connect(settings.db_path))

    def with_provider(self, provider: LLMProvider) -> Assistant:
        """A second mode over the *same* loaded index and database.

        Mode switching must not mean loading the embedding model and FAISS index
        twice -- that is seconds of latency and hundreds of MB for a view that
        differs only in which model writes the final paragraph. It also makes
        `--compare` a fair comparison: both modes answer from byte-identical
        retrieval, so any difference is the model's.

        The returned assistant shares this one's connection *and its lock*;
        close the original only.
        """
        return Assistant(provider, self.index, self.conn, self.registry, self.db_lock)

    # ------------------------------------------------------------------ ask --

    def ask(
        self, question: str, *, top_k: int = 8, capture_prompt: bool = False
    ) -> Answer:
        trace_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        answer = Answer(
            question=question,
            text="",
            mode=self.provider.name,
            model=self.provider.model,
            trace_id=trace_id,
        )

        decision = route(question, self.provider)
        answer.intent = str(decision.intent)
        if decision.fallback:
            answer.notes.append("router unavailable; defaulted to semantic search")
        log.info(
            "routed", trace_id=trace_id, intent=str(decision.intent),
            entity=decision.entity_name, fallback=decision.fallback,
        )

        if decision.intent is Intent.OUT_OF_SCOPE:
            return self._finish(answer, OUT_OF_SCOPE_MESSAGE, started, refused=True)

        retrieval_started = time.perf_counter()
        try:
            with self.db_lock:
                result, early = self._retrieve(question, decision, top_k)
        except sqlite3.Error as exc:
            log.exception("retrieval_failed", trace_id=trace_id)
            answer.error = f"retrieval: {exc}"
            return self._finish(
                answer, f"Could not read the CRM index: {exc}", started, refused=True
            )
        answer.retrieval_ms = (time.perf_counter() - retrieval_started) * 1000

        # Ambiguous or unknown company: answer deterministically, do not generate.
        # Letting the model phrase this risks it inventing a third candidate.
        if early is not None:
            return self._finish(answer, early, started, refused=True)

        if result.is_empty:
            # An empty result that knows *why* it is empty must say so. A SQL
            # scan that matched nothing because a filter value does not exist
            # ("no ticket has status=billing") is a far more useful answer than
            # the generic nothing-found line, and it is the difference between
            # a dead end and a correction the user can act on.
            explanation = f" {result.summary}." if result.summary else ""
            return self._finish(
                answer,
                "I could not find anything in the CRM data that answers this. "
                "Nothing in the records, tickets, emails, notes, or documents "
                f"matches.{explanation}",
                started,
                refused=True,
            )

        answer.sources = [Source.from_chunk(c) for c in result.chunks]
        answer.source_types = sorted({s.source_type for s in answer.sources})
        answer.exact = result.exact
        if result.summary:
            answer.notes.append(result.summary)

        # Both checks run over the retrieved set before anything is generated,
        # and both attach their findings to the answer directly. A conflict the
        # model declines to mention is still reported; an injection attempt the
        # model correctly ignores is still visible to whoever reads the answer.
        suspicions = safety.scan(result.chunks, trace_id=trace_id)
        answer.flagged_sources = [s.ref for s in suspicions]
        answer.notes += [f"WARNING: {s.describe()}" for s in suspicions]

        answer.conflicts = find_conflicts(result.chunks)
        answer.notes += [f"CONFLICT: {c.describe()}" for c in answer.conflicts]
        if answer.conflicts or suspicions:
            log.info(
                "sources_flagged",
                trace_id=trace_id,
                conflicts=len(answer.conflicts),
                suspicious=len(suspicions),
            )

        # A pure aggregation is a database question with one correct answer that
        # SQL has already produced completely. There is nothing for a language
        # model to synthesise, and asking it to narrate the rows only lets it
        # disagree with them -- which it did, repeatedly: it miscounted 5 rows as
        # "two", then argued that "In Progress" and "Pending Customer" tickets
        # were not really open, contradicting the result set it was handed.
        #
        # Three successive prompt fixes each improved it without making it
        # reliable, which is the signal to stop prompting and change layer. The
        # deterministic answer is rendered directly, exactly as ambiguity and
        # refusal already are. Faster, and correct by construction.
        if decision.intent is Intent.AGGREGATE_FILTER and result.facts:
            return self._finish(answer, self._render_aggregate(result), started)

        extra = "\n\n".join(
            part
            for part in (conflict_notice(answer.conflicts), injection_notice(suspicions))
            if part
        )

        system, user = self.build_prompt(question, decision, result, extra=extra)
        if capture_prompt:
            answer.prompt = {"system": system, "user": user}

        generation_started = time.perf_counter()
        try:
            completion = self.provider.complete(system, user, max_tokens=900)
        except GenerationError as exc:
            log.warning("generation_failed", trace_id=trace_id, error=str(exc))
            # Retrieval succeeded, so the sources are still useful: surface them
            # rather than discarding work the user can act on.
            answer.error = f"generation: {exc}"
            return self._finish(
                answer, f"Could not generate an answer. {exc}", started, refused=True
            )
        answer.generation_ms = (time.perf_counter() - generation_started) * 1000
        answer.input_tokens = completion.input_tokens
        answer.output_tokens = completion.output_tokens
        answer.estimated_cost_usd = completion.estimated_cost_usd

        return self._finish(answer, completion.text, started)

    # ------------------------------------------------------------- internals --

    def _retrieve(
        self, question: str, decision: Route, top_k: int
    ) -> tuple[RetrievalResult, str | None]:
        """Dispatch to the right retrieval tool. Returns (result, early_reply)."""
        needs_entity = decision.intent in (Intent.ENTITY_PROFILE, Intent.DRAFT_EMAIL)

        if needs_entity and decision.entity_name:
            resolution = self.registry.resolve(decision.entity_name)
            if resolution.status is ResolutionStatus.AMBIGUOUS:
                return RetrievalResult(), ambiguity_message(resolution)
            if resolution.status is ResolutionStatus.NOT_FOUND:
                return RetrievalResult(), not_found_message(decision.entity_name)

            assert resolution.match is not None
            entity = resolution.match
            if entity.entity_type == "customer":
                if decision.intent is Intent.ENTITY_PROFILE:
                    return entity_profile(self.index, self.conn, entity.entity_id), None
                # Email drafts need the recent conversation, not the whole file.
                return (
                    semantic_search(
                        self.index, question, top_k=top_k, customer_id=entity.entity_id
                    ),
                    None,
                )
            # Leads have no customer_id, so there is nothing to join on: fall
            # back to searching the lead's own text.
            return semantic_search(self.index, entity.canonical_name, top_k=top_k), None

        if decision.intent is Intent.AGGREGATE_FILTER:
            return (
                aggregate_tickets(
                    self.conn, filters=decision.filters, only_open=decision.only_open
                ),
                None,
            )

        return semantic_search(self.index, question, top_k=top_k), None

    @staticmethod
    def _render_aggregate(result: RetrievalResult) -> str:
        """Format an exact result set without involving the model."""
        lines = [result.facts.strip(), ""]
        for chunk in result.chunks:
            lines.append(f"  {chunk.citation()} {chunk.text}")
        return "\n".join(lines).strip()

    @staticmethod
    def build_prompt(
        question: str,
        decision: Route,
        result: RetrievalResult,
        *,
        extra: str = "",
    ) -> tuple[str, str]:
        """The exact (system, user) pair that will be sent to the provider.

        Public and separate from the call that sends it, for two reasons: it is
        what `--show-prompt` prints, and it lets a test assert what leaves this
        machine without needing a provider, a network, or an AWS account.
        """
        context = result.context_block()
        if decision.intent is Intent.DRAFT_EMAIL:
            # A draft is the worst place to let a conflict pass silently: an
            # unqualified "two weeks" in an email to a customer is a commitment.
            return build_email_prompt(question, context, extra=extra)
        return build_answer_prompt(
            question,
            context,
            exact=result.exact,
            row_count=result.row_count,
            facts=result.facts,
            extra=extra,
        )

    @staticmethod
    def _validate_citations(answer: Answer) -> None:
        """Flag citations that do not resolve to a retrieved source.

        Grounding is only meaningful if it is checkable. In testing, a draft
        cited [sales_note:NOTE-067] -- a plausible id that was never retrieved.
        A reader cannot distinguish that from a real reference, so the system
        checks every citation against the sources it actually supplied and says
        so when one does not match, rather than trusting the model's own
        self-report.
        """
        valid = {s.ref for s in answer.sources}
        seen: list[str] = []
        cited: list[str] = []

        def keep(ref: str) -> None:
            if ref not in cited:
                cited.append(ref)

        for match in _BRACKET.finditer(answer.text):
            body = match.group(1)
            if resolved := _resolve_citation(body, valid, answer.sources):
                for ref in resolved:
                    keep(ref)
            elif _is_citation_attempt(body) and (raw := f"[{body}]") not in seen:
                seen.append(raw)

        # Nested manglings need no special case: the 7B model's
        # "[document:Escalation Policy (ref:[document:Escalation Policy])]" is
        # scanned by a pattern that excludes brackets from the body, so the
        # inner, well-formed reference matches on its own and the broken outer
        # wrapper is simply not a bracket. An earlier substring-based repair for
        # this is gone -- it cannot fire now, and unreachable safety code is
        # indistinguishable from safety code that works.

        answer.invalid_citations = seen
        answer.cited_refs = cited
        if seen:
            answer.notes.append(
                f"WARNING: {len(seen)} citation(s) do not match any retrieved "
                f"source and may be fabricated: {', '.join(seen)}"
            )
        if answer.sources and not cited:
            answer.notes.append(
                "WARNING: this answer cites no retrieved source, so none of it "
                "could be checked against the data"
            )

    @staticmethod
    def _check_synthesis(answer: Answer) -> None:
        """Report when a multi-source question was answered from one source.

        The assignment asks for synthesis across records, notes, tickets, and
        email rather than a paraphrase of the top passage. Whether that happened
        is not assertable in a unit test -- it depends on the model -- but it is
        *observable*: the citations name which of the retrieved source types the
        answer actually drew on. When several types were retrieved and only one
        was used, the answer may be a summary of the first thing found, and the
        reader is told so rather than left to compare the lists themselves.

        Only entity questions are checked. "What is the escalation contact?"
        retrieves tickets and sales notes alongside the policy, and answering it
        purely from the policy document is correct, not narrow -- flagging that
        would attach a caveat to a perfect answer.
        """
        if answer.intent not in (str(Intent.ENTITY_PROFILE), str(Intent.DRAFT_EMAIL)):
            return
        if len(answer.source_types) < 3 or not answer.cited_refs:
            return
        by_ref = {s.ref: s.source_type for s in answer.sources}
        used = {by_ref[ref] for ref in answer.cited_refs if ref in by_ref}
        if len(used) <= 1:
            answer.notes.append(
                f"this answer cites {len(used)} of the {len(answer.source_types)} "
                f"source types retrieved ({', '.join(answer.source_types)}); it may "
                f"not reflect the full record"
            )

    @staticmethod
    def _finish(answer: Answer, text: str, started: float, *, refused: bool = False) -> Answer:
        answer.text = text
        answer.refused = refused
        answer.latency_ms = (time.perf_counter() - started) * 1000
        if refused:
            answer.sources = answer.sources if answer.sources else []
        else:
            Assistant._validate_citations(answer)
            Assistant._check_synthesis(answer)
        log.info(
            "answered",
            trace_id=answer.trace_id,
            intent=answer.intent,
            refused=answer.refused,
            sources=len(answer.sources),
            source_types=len(answer.source_types),
            conflicts=len(answer.conflicts),
            flagged_sources=len(answer.flagged_sources),
            invalid_citations=len(answer.invalid_citations),
            total_ms=round(answer.latency_ms),
        )
        return answer

    def close(self) -> None:
        self.conn.close()


def source_type_filter(*types: SourceType) -> frozenset[SourceType]:
    return frozenset(types)
