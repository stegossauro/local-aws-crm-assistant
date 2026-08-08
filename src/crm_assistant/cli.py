"""Command-line interface: `crm-assistant "..."`, or an interactive session.

Runs in either mode (`--mode local|bedrock`), and can run both at once
(`--compare`) to put the two answers side by side over identical retrieval.
"""

from __future__ import annotations

import argparse
import json
import sys

from crm_assistant.assistant import Answer, Assistant
from crm_assistant.config import settings
from crm_assistant.generation import MODES, CostLedger, make_provider
from crm_assistant.generation.pricing import UnpricedModelError
from crm_assistant.logging import configure_logging

BOLD, DIM, GREEN, YELLOW, CYAN, RESET = (
    "\033[1m", "\033[2m", "\033[32m", "\033[33m", "\033[36m", "\033[0m"
)


def _cost_note(answer: Answer) -> str:
    """Per-answer spend, shown only when a mode actually costs money."""
    if answer.estimated_cost_usd <= 0:
        return ""
    return (
        f" cost=${answer.estimated_cost_usd:.5f} "
        f"tokens={answer.input_tokens}in/{answer.output_tokens}out"
    )


def render_prompt(answer: Answer) -> None:
    """Everything that left this machine, verbatim.

    The README states what is and is not sent to AWS. This prints it, so the
    claim can be checked rather than believed -- including the absence of
    contact emails and phone numbers, which are held back at indexing time.
    A deterministic answer produces no prompt at all, because no model was
    called: that is the strongest form of the claim.
    """
    if not answer.prompt:
        print(
            f"{CYAN}--- sent to {answer.mode}: NOTHING "
            f"(answered deterministically; the model was never called){RESET}"
        )
        return
    for role in ("system", "user"):
        body = answer.prompt.get(role, "")
        print(f"{CYAN}{'=' * 70}\n {role.upper()} -> {answer.mode} "
              f"({len(body):,} chars)\n{'=' * 70}{RESET}")
        print(f"{DIM}{body}{RESET}")


def render(answer: Answer, *, show_excerpts: bool = False,
           show_prompt: bool = False) -> None:
    if show_prompt:
        render_prompt(answer)
    colour = YELLOW if answer.refused else GREEN
    print(f"\n{colour}{answer.text}{RESET}\n")

    if answer.sources:
        print(f"{BOLD}Sources ({len(answer.sources)}){RESET}")
        for source in answer.sources:
            print(f"  {source.ref:<28} {DIM}{source.origin}{RESET}")
            if show_excerpts and source.excerpt:
                print(f"      {DIM}{source.excerpt}{RESET}")
    elif not answer.refused:
        print(f"{YELLOW}(no sources - this answer is not grounded){RESET}")

    for note in answer.notes:
        # Conflicts and injection findings are the two things a reader must not
        # skim past, so they are the two that are not dimmed.
        if note.startswith("WARNING"):
            marker = YELLOW
        elif note.startswith("CONFLICT"):
            marker = CYAN
        else:
            marker = DIM
        print(f"{marker}note: {note}{RESET}")
    print(
        f"{DIM}mode={answer.mode} model={answer.model} intent={answer.intent} "
        f"exact={answer.exact} trace={answer.trace_id}{_cost_note(answer)} "
        f"({answer.latency_ms:.0f}ms total = {answer.retrieval_ms:.0f}ms retrieval "
        f"+ {answer.generation_ms:.0f}ms generation){RESET}"
    )


def render_comparison(answers: list[Answer], *, show_prompt: bool = False) -> None:
    """Both modes on one question, then a summary line of the trade-off.

    The point of the demo is not that two modes exist but that switching them
    changes exactly one thing. Retrieval is shared, so the sources are the same
    by construction and only the prose, latency, and cost differ.
    """
    for answer in answers:
        print(f"\n{CYAN}{BOLD}{'=' * 70}\n {answer.mode.upper()}  ({answer.model})\n"
              f"{'=' * 70}{RESET}")
        render(answer, show_prompt=show_prompt)

    print(f"\n{BOLD}Comparison{RESET}")
    for answer in answers:
        if answer.estimated_cost_usd > 0:
            cost = f"${answer.estimated_cost_usd:.5f}"
        elif answer.mode == "local":
            cost = "free (local)"
        else:
            # A deterministic reply -- ambiguity, refusal, or an exact SQL
            # aggregation -- never reaches the model, so it costs nothing even
            # on Bedrock, and no CRM data left the machine.
            cost = "$0 (no generation)"
        print(
            f"  {answer.mode:<9} {answer.latency_ms:>7.0f}ms  {cost:>14}  "
            f"{len(answer.sources)} sources  intent={answer.intent}"
        )
    refs = [{s.ref for s in a.sources} for a in answers]
    if len(refs) == 2:
        verdict = "identical" if refs[0] == refs[1] else "DIFFERENT"
        print(f"  {DIM}retrieved sources: {verdict} across modes{RESET}")


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="crm-assistant", description="Grounded CRM assistant (local or Bedrock)."
    )
    parser.add_argument("question", nargs="*", help="question to ask; omit for interactive mode")
    parser.add_argument(
        "--mode", choices=MODES, default=settings.mode,
        help=f"which model generates the answer (default: {settings.mode})",
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="answer with both modes over the same retrieval and compare",
    )
    parser.add_argument(
        "--fallback-local", action="store_true",
        help="if Bedrock fails, answer locally instead of reporting the outage",
    )
    parser.add_argument("--model", default=None, help="override the model id for --mode")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--show-excerpts", action="store_true", help="print source snippets")
    parser.add_argument(
        "--show-prompt", action="store_true",
        help="print the exact system and user messages sent to the model",
    )
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args()

    configure_logging(args.log_level, json_output=False)

    modes = list(MODES) if args.compare else [args.mode]
    try:
        providers = {m: make_provider(m, model=args.model if m == args.mode else None)
                     for m in modes}
        if args.fallback_local and "local" not in providers:
            providers["local"] = make_provider("local")
    except (UnpricedModelError, ValueError) as exc:
        print(f"{exc}", file=sys.stderr)
        return 1

    # An unhealthy provider is only fatal when nothing else can answer. In
    # compare mode the comparison is still informative with one side failing,
    # and under --fallback-local the whole point is to survive exactly this.
    status = {mode: provider.health() for mode, provider in providers.items()}
    recoverable = args.compare or args.fallback_local

    if not any(healthy for healthy, _ in status.values()):
        for mode, (_, detail) in status.items():
            print(f"{mode} mode unavailable: {detail}", file=sys.stderr)
        return 1
    if not recoverable and not status[args.mode][0]:
        print(f"{args.mode} mode unavailable: {status[args.mode][1]}", file=sys.stderr)
        return 1
    for mode, (healthy, detail) in status.items():
        if not healthy:
            print(f"{YELLOW}warning: {mode} mode unavailable: {detail}{RESET}",
                  file=sys.stderr)

    try:
        primary = Assistant.create(providers[modes[0]])
    except FileNotFoundError as exc:
        print(f"{exc}", file=sys.stderr)
        return 1

    views = {modes[0]: primary}
    for mode in modes[1:]:
        views[mode] = primary.with_provider(providers[mode])
    if args.fallback_local and "local" not in views:
        views["local"] = primary.with_provider(providers["local"])

    def ask(question: str) -> list[Answer]:
        answers = [
            views[m].ask(question, top_k=args.top_k, capture_prompt=args.show_prompt)
            for m in modes
        ]
        if args.fallback_local:
            for i, answer in enumerate(answers):
                if answer.error and answer.mode != "local":
                    retry = views["local"].ask(question, top_k=args.top_k)
                    retry.notes.append(
                        f"{answer.mode} unavailable ({answer.error}); answered locally"
                    )
                    answers[i] = retry
        return answers

    try:
        if args.question:
            answers = ask(" ".join(args.question))
            if args.json:
                payload = (
                    [a.to_dict() for a in answers] if args.compare else answers[0].to_dict()
                )
                print(json.dumps(payload, indent=2))
            elif args.compare:
                render_comparison(answers, show_prompt=args.show_prompt)
            else:
                render(answers[0], show_excerpts=args.show_excerpts,
                       show_prompt=args.show_prompt)
            return 0

        banner = " + ".join(f"{m}:{providers[m].model}" for m in modes)
        print(f"{BOLD}CRM assistant{RESET} [{banner}]. Ctrl-D or 'exit' to quit.")
        while True:
            try:
                question = input(f"\n{BOLD}>{RESET} ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if question.lower() in {"exit", "quit"}:
                return 0
            if not question:
                continue
            answers = ask(question)
            if args.compare:
                render_comparison(answers, show_prompt=args.show_prompt)
            else:
                render(answers[0], show_excerpts=args.show_excerpts,
                       show_prompt=args.show_prompt)
    finally:
        primary.close()
        if "bedrock" in modes:
            print(f"{DIM}bedrock spend: {CostLedger().summary()}{RESET}")


if __name__ == "__main__":
    raise SystemExit(main())
