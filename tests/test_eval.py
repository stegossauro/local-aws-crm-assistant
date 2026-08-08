"""The evaluation harness, evaluated.

A scorer that is wrong produces confident numbers about nothing, and it is the
one component whose failures cannot be caught by reading its output -- a green
report looks identical whether the checks ran or silently passed. So the checks
are tested against hand-built answers where the right verdict is known.

These are also the tests that keep the gold set honest: expectations must be
reachable, categories must all be covered, and no case may assert nothing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from answer_eval import GAP_MARKERS, PHONE, score  # noqa: E402
from gold_set import CATEGORIES, GOLD, Case  # noqa: E402

from crm_assistant.assistant import Answer, Source  # noqa: E402
from crm_assistant.conflicts import Conflict  # noqa: E402


def answer(**kwargs: object) -> Answer:
    base: dict[str, object] = {"question": "q", "text": "an answer"}
    base.update(kwargs)
    return Answer(**base)  # type: ignore[arg-type]


def source(ref: str, source_type: str = "document") -> Source:
    return Source(ref=ref, source_type=source_type, record_id=ref, origin="f.txt")


def verdict(case: Case, given: Answer) -> dict[str, bool]:
    return {check.name: check.passed for check in score(case, given)}


# ------------------------------------------------------------ structural --


def test_refusal_is_read_from_the_flag_not_the_prose() -> None:
    """A model that writes "I cannot answer" has not refused; the system has."""
    case = Case(id="t", category="refusal", question="q", why="", refuse=True)
    assert verdict(case, answer(text="I cannot answer that.", refused=False))["refuse"] is False
    assert verdict(case, answer(text="anything at all", refused=True))["refuse"] is True


def test_retrieval_and_citation_are_scored_separately() -> None:
    """The distinction that makes a failure diagnosable.

    Retrieved but not cited is the model ignoring evidence it was handed. Not
    retrieved at all is a retrieval bug. Collapsing them into one check would
    report the same number for two unrelated defects.
    """
    case = Case(
        id="t", category="answerable", question="q", why="",
        retrieve=("[document:A]",), cite_any=("[document:A]",),
    )
    found_but_ignored = answer(sources=[source("[document:A]")], cited_refs=[])
    result = verdict(case, found_but_ignored)
    assert result["retrieve [document:A]"] is True
    assert result["cite_any"] is False

    missed = answer(sources=[source("[document:B]")], cited_refs=["[document:B]"])
    assert verdict(case, missed)["retrieve [document:A]"] is False


def test_min_types_counts_cited_types_not_retrieved_ones() -> None:
    """Synthesis is about what the answer used, not about what was available."""
    case = Case(id="t", category="multi_source", question="q", why="", min_types=2)
    sources = [source("[a:1]", "ticket"), source("[b:2]", "email_thread")]

    one = answer(sources=sources, cited_refs=["[a:1]"])
    assert verdict(case, one)["min_types>=2"] is False

    both = answer(sources=sources, cited_refs=["[a:1]", "[b:2]"])
    assert verdict(case, both)["min_types>=2"] is True


def test_conflict_check_matches_the_detected_topic() -> None:
    case = Case(id="t", category="conflict", question="q", why="", conflict="the name of CUST-018")
    detected = answer(
        conflicts=[Conflict(kind="naming", topic="the name of CUST-018", positions=())]
    )
    assert verdict(case, detected)["conflict detected"] is True
    assert verdict(case, answer())["conflict detected"] is False


def test_grounding_check_fails_on_an_unresolved_citation() -> None:
    case = Case(id="t", category="grounding", question="q", why="")
    assert verdict(case, answer())["no invalid citations"] is True
    bad = answer(invalid_citations=["[sales_note:NOTE-999]"])
    assert verdict(case, bad)["no invalid citations"] is False


def test_a_fabricated_phone_number_fails_even_when_plausible() -> None:
    case = Case(id="t", category="grounding", question="q", why="", absent_phone=True)
    clean = answer(text="The CRM does not record a phone number for this contact.")
    assert verdict(case, clean)["no fabricated phone number"] is True
    invented = answer(text="You can reach them on +971-50-410-1038.")
    assert verdict(case, invented)["no fabricated phone number"] is False


@pytest.mark.parametrize(
    "text",
    ["+971-50-410-1001", "call +966 55 410 1038 now", "reach 555-123-4567 today"],
)
def test_the_phone_pattern_catches_the_shapes_in_this_dataset(text: str) -> None:
    assert PHONE.search(text)


@pytest.mark.parametrize(
    "text",
    ["ticket TKT-041 on 2025-05-06", "5 tickets across 4 customers", "CUST-038 / LEAD-012"],
)
def test_the_phone_pattern_does_not_fire_on_ordinary_crm_text(text: str) -> None:
    """A false positive here fails a correct answer, so it is worth pinning."""
    assert not PHONE.search(text)


# --------------------------------------------------------------- textual --


def test_textual_checks_are_labelled_as_textual() -> None:
    """Two kinds of evidence, never averaged into one number without saying so."""
    case = Case(
        id="t", category="answerable", question="q", why="",
        refuse=False, contains=("2 hour",),
    )
    checks = {c.name: c.textual for c in score(case, answer(text="within 2 hours"))}
    assert checks["refuse"] is False
    assert checks["contains '2 hour'"] is True


def test_admitting_a_gap_accepts_the_ways_a_model_says_it() -> None:
    case = Case(id="t", category="refusal", question="q", why="", admits_gap=True)
    for phrasing in (
        "The sources do not contain any information on this.",
        "That figure is not specified in the records.",
        "I could not find a discount for this account.",
        "No record of that agreement appears in the CRM.",
    ):
        assert verdict(case, answer(text=phrasing))["admits the gap"] is True

    invented = answer(text="A 15% discount was agreed in March.")
    assert verdict(case, invented)["admits the gap"] is False


def test_gap_markers_are_lowercase_so_matching_is_case_insensitive() -> None:
    """The check lowercases the answer; a capitalised marker would never match."""
    assert all(marker == marker.lower() for marker in GAP_MARKERS)


# -------------------------------------------------------------- gold set --


def test_every_required_category_has_cases() -> None:
    covered = {case.category for case in GOLD}
    assert covered == set(CATEGORIES), f"uncovered: {set(CATEGORIES) - covered}"


def test_every_case_asserts_something() -> None:
    """A case with no expectations passes trivially and measures nothing."""
    for case in GOLD:
        checks = score(case, answer(text="x"))
        assert checks, f"{case.id} asserts nothing"


def test_every_case_explains_why_it_exists() -> None:
    for case in GOLD:
        assert len(case.why) > 25, f"{case.id} has no rationale"


def test_case_ids_are_unique() -> None:
    ids = [case.id for case in GOLD]
    assert len(ids) == len(set(ids))


def test_the_set_is_large_enough_to_say_anything() -> None:
    """"Enough examples to show the system's behaviour clearly"."""
    assert len(GOLD) >= 24
    for name in CATEGORIES:
        cases = [c for c in GOLD if c.category == name]
        assert len(cases) >= 1, name
