# CRM Assistant — grounded RAG over internal company data

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Amazon Bedrock](https://img.shields.io/badge/Amazon%20Bedrock-Claude%20Haiku%204.5-FF9900?logo=amazonaws&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5--7B-000000?logo=ollama&logoColor=white)
![FAISS + BM25](https://img.shields.io/badge/retrieval-FAISS%20%2B%20BM25%20hybrid-4B8BBE)
![tests](https://img.shields.io/badge/tests-178%20passing-2F6B3A)
![mypy](https://img.shields.io/badge/mypy-strict-1E4B7A)
![AWS cost](https://img.shields.io/badge/AWS%20spend-%E2%82%AC0.37%20total-9C5614)

A question-answering assistant over a company's CRM records, leads, support
tickets, sales notes, meeting notes, email threads, and internal documents.

> **📄 [Read the full submission document →](https://claude.ai/code/artifact/796ed40b-f62c-414a-9fa0-9729f8cfcf92)**
> Architecture, retrieval and grounding design, eight real question/answer
> transcripts, evaluation results, AWS cost and teardown, and a demo script —
> in one page.

It runs in **two modes over one codebase**:

| Mode | Generation | Needs AWS? | Cost |
|---|---|---|---|
| **local** (default) | Qwen2.5-7B-Instruct via Ollama, on your machine | no | free |
| **bedrock** | Claude Haiku 4.5 via Amazon Bedrock, `eu-central-1` | yes | **$0.0041/question, measured** |

Retrieval, grounding, citation checking, ambiguity handling, conflict detection,
injection containment, and refusal live *above* the model interface, so
switching modes changes which model writes the prose. `--compare` answers one
question both ways and prints the difference.

One honest caveat, found by the evaluation rather than assumed away: **routing
also runs on the model being tested.** Given the same route the two modes
retrieve identically — that is structural, and tested — but the models can
choose *different* routes for the same question, and then retrieval differs
too. `--compare` and the eval harness both report when that happens instead of
claiming it cannot.

The behaviours the brief calls for are enforced in **code rather than in the
prompt**, because a prompt can be talked out of them and because a control the
model can decline to apply is not a control. Conflicting sources, ambiguous and
duplicated company names, unanswerable questions, and retrieved text that reads
as an instruction are each detected deterministically and reported on the answer
whether or not the model mentions them — see
[Grounding and source tracking](#grounding-and-source-tracking).

---

## Quick start

Four commands from a clean checkout:

```bash
brew install uv ollama            # prerequisites (macOS; see below for Linux)
brew services start ollama
ollama pull qwen2.5:7b-instruct   # ~4.7 GB, one time

make bootstrap                    # pinned Python 3.12 + all dependencies
make ingest                       # dataset -> SQLite + chunk manifest
make index                        # chunks -> BM25 + vector index
make preflight                    # verify this machine can run a demo
```

Then ask a question:

```bash
crm-assistant "What is the support SLA for critical issues?"
```

Bedrock mode is optional and adds one setup step — see
[AWS Bedrock mode](#aws-bedrock-mode). **Local mode never touches AWS**, so a
reviewer with no AWS account can run everything except that one mode.

`make preflight` is the fastest way to confirm a machine is ready — it checks the
Python version, every critical import, the Ollama server and model, index health,
and (optionally) Bedrock reachability, then tells you exactly which command fixes
anything missing.

### Prerequisites

| Requirement                               | Why                                                                                                                    | Install                      |
| ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| **Python 3.12**                     | `torch` and `faiss-cpu` wheels lag newer CPython releases; 3.13/3.14 will fail to install. `uv` pins it for you. | handled by`make bootstrap` |
| **[uv](https://docs.astral.sh/uv/)** | Reproducible environment and Python pinning                                                                            | `brew install uv`          |
| **[Ollama](https://ollama.com)**     | Runs the local LLM                                                                                                     | `brew install ollama`      |
| ~8 GB free RAM                            | 7B model at Q4 needs ~5 GB                                                                                             | —                           |

On Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh` and
`curl -fsSL https://ollama.com/install.sh | sh`, then `ollama serve &`. Everything
else is identical.

> **Two one-time downloads happen at setup, not at query time:** the LLM weights
> (`ollama pull`) and the embedding model (~130 MB, fetched from HuggingFace on
> first index build and then cached). After that, **no query touches the
> network** — no AWS, no hosted API. Inference never leaves the machine.

---

## Running it

### Command line

```bash
crm-assistant "What is the support SLA for critical issues?"   # one-shot
crm-assistant                                                  # interactive
crm-assistant "..." --json                                     # machine-readable
crm-assistant "..." --show-excerpts                            # print source snippets
crm-assistant "..." --show-prompt                              # exact payload sent to the model

crm-assistant --mode bedrock "..."        # same question, answered on AWS
crm-assistant --compare "..."             # both modes, side by side
crm-assistant --mode bedrock --fallback-local "..."   # survive an AWS outage
```

Every answer prints its sources, the intent it was routed to, whether the result
is exact, a trace id, a latency breakdown, and — in Bedrock mode — the tokens
and dollars that answer cost. Detected source disagreements print as `CONFLICT:`
notes and sources containing instruction-like text as `WARNING:` notes,
independently of whether the model mentioned either.

```bash
make scan-corpus    # every disagreement and injection pattern in the dataset
```

### HTTP API

Mode is chosen **per request**, so one running server answers both ways without
a restart:

```bash
make serve      # http://localhost:8000  (docs at /docs)

curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Which customers have open critical tickets?"}' | jq
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Summarise Vertex Telecom", "mode": "bedrock"}' | jq

curl -s localhost:8000/health | jq                   # per-mode availability
curl -s localhost:8000/cost | jq                     # measured AWS spend
curl -s localhost:8000/sources/ticket/TKT-035 | jq   # audit a citation
```

Alongside the answer and its sources, every response carries `cited_refs` and
`source_types` (which sources the answer actually used), `conflicts` (structured
disagreements between the retrieved sources), `flagged_sources` (retrieved text
that tried to issue instructions), `invalid_citations`, timings, and usage.

### Rebuilding after the dataset changes

```bash
make reindex    # ingest + index, full rebuild
```

Ingestion is a **full rebuild**, so adding, editing, *and deleting* files are all
handled by the same command — an upsert-based index would silently keep records
for files you removed. Classification is by file *content*, so a new file works
without code changes wherever you put it.

---

## Architecture

```
                    ┌──────────── INGEST (deterministic, no LLM) ─────────────┐
   dataset/  ──────▶│ recursive walk → classify by content → parse → chunk    │
                    └──────┬──────────────────────────────────┬───────────────┘
                           ▼                                  ▼
                 ┌──────────────────┐             ┌────────────────────────┐
                 │ SQLite           │             │ Hybrid index           │
                 │ facts + joins    │             │ BM25 + FAISS, RRF      │
                 └────────┬─────────┘             └───────────┬────────────┘
                          │                                   │
              ┌───────────┴───────────────────────────────────┴────────────┐
              │ RETRIEVAL TOOLS                                            │
              │  semantic_search   ranked hybrid search over documents     │
              │  entity_profile    deterministic join on customer_id       │
              │  aggregate_filter  exact SQL predicate over records        │
              └───────────────────────────┬────────────────────────────────┘
                                          ▼
                          ┌───────────────────────────────┐
                          │ ROUTER (constrained JSON)     │
                          └───────────────┬───────────────┘
                                          ▼
            ┌────────── SOURCE CHECKS (deterministic, pre-generation) ─────────┐
            │  conflicts   disjoint quantities + name variants, per account    │
            │  injection   fence neutralisation + 7 override patterns          │
            └──────────────────────────┬───────────────────────────────────────┘
                                       ▼
              ┌───────────── GENERATION — LLMProvider ─────────────┐
              │  OllamaProvider            │  BedrockProvider      │
              │  Qwen2.5-7B, on host       │  Claude Haiku 4.5     │
              │  format=<json schema>      │  forced tool use      │
              │  free                      │  priced + capped      │
              └───────────────────────┬────────────────────────────┘
                                      ▼
                     ┌──────────────────────────────────┐
                     │ CITATION VALIDATION              │
                     │ resolve, or report as unchecked  │
                     └────────────────┬─────────────────┘
                                      ▼
              answer + citations + conflicts + warnings + trace + cost
```

Findings from the source checks are attached to the answer directly, not only
handed to the model — so a conflict the model declines to mention is still
reported, and an injection attempt it correctly ignores is still visible.

Everything above the provider line is shared. The two providers implement one
five-method interface, which is why "the same assistant behaviour in both modes"
is a structural property rather than two code paths kept in sync by hand.

### The central design decision

The required use cases are **not one retrieval problem but three**, and treating
them uniformly gets two of them wrong:

| Question                                      | Needs                             | Vector search?             |
| --------------------------------------------- | --------------------------------- | -------------------------- |
| "What's the SLA for critical issues?"         | similarity over documents         | ✅ works                   |
| "Summarise Vertex Telecom's history"          | *every* record for one customer | ⚠️ silently incomplete   |
| "Which customers have open critical tickets?" | completeness over a predicate     | ❌ structurally impossible |

Top-k similarity has no completeness guarantee and — worse — **no way to detect
that it missed something**. So aggregation runs as a SQL predicate over the whole
table, and entity summaries run as a deterministic join on `customer_id`. Only
genuinely semantic questions go to the vector index.

### Retrieval: measured, not assumed

Hybrid retrieval (BM25 + dense, fused with Reciprocal Rank Fusion) is justified
by measurement. `make eval-retrieval` runs 20 gold questions against the same
corpus in three modes:

| recall@k | **hybrid** | dense-only | sparse-only |
| -------- | ---------------- | ---------- | ----------- |
| k=1      | **85%**    | 60%        | 40%         |
| k=3      | **85%**    | 75%        | 60%         |
| k=5      | **85%**    | 80%        | 65%         |
| k=8      | **90%**    | 85%        | 65%         |

Dense embeddings are weak on exact tokens (`CUST-019`, `TKT-041`, `AllMessage`);
BM25 is weak on paraphrase ("can a client get their money back?" → refund
policy). Each covers the other's blind spot.

**An honest detour:** plain RRF initially made things *worse* on paraphrase
questions — 62% fused vs 75% dense-only. Diagnosis: on a paraphrase query BM25
returns noise, and RRF lets a chunk that is mediocre in *both* rankings outscore
one that is excellent in a single ranking. The fix is an **adaptive fusion gate**
— BM25 joins the fusion only when its own score distribution is peaked
(`top / mean(top-10) ≥ 1.30`), meaning it actually found something
discriminative. Measured separation was clean: keyword queries score 1.42–2.74,
noise queries 1.09–1.16. Pruning individual candidates was tried first and did
not help; the decision has to be per query, for the retriever as a whole.

### Handling structured vs unstructured data

| Data                                      | Treatment                                                                                                                                                                                                       |
| ----------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Structured** (CSV, JSON)          | Parsed into typed models → real SQLite tables with indexes. Each row is*also* rendered into a natural-language sentence before embedding — a raw comma-delimited row embeds poorly, a sentence embeds well. |
| **Unstructured** (`.txt` docs)    | Section-packed to ~1200 chars with the document title prefixed to every chunk (so "First response within 2 hours" is retrievable and self-explanatory). FAQs split one chunk per Q/A pair.                      |
| **Semi-structured** (meeting notes) | Header block (`Client:`, `Customer ID:`) parsed into metadata; body kept as text. This is what lets a free-text note join to a customer record.                                                             |

Every chunk carries `customer_id`, `source_type`, and a stable `chunk_id`, which
is what makes filtered retrieval and precise citation possible.

**What this does not handle.** Tables inside `.txt` documents are packed as prose
and lose their column structure, so a figure is retrievable but its row and
column headers may not travel with it. Numbers in unstructured text are never
promoted to typed fields — the conflict detector reads them back out with regular
expressions rather than querying them, which is why it targets a closed list of
topics instead of any quantity. Attachments, images, and PDFs are out of scope
entirely. And a document's *recency* is not modelled: nothing in a `.txt` policy
says when it superseded another, so when two documents disagree the system
reports both rather than preferring the newer one, because it cannot tell which
is newer.

---

## Grounding and source tracking

Every answer states the sources it used. Citations are `[source_type:record_id]`
(e.g. `[ticket:TKT-035]`), and each resolves to a real record you can fetch via
`GET /sources/{type}/{id}`.

Grounding is **checked, not trusted**: after generation the system extracts every
citation and verifies it against the sources actually retrieved. Three outcomes
are distinguished, because they are three different problems:

| Outcome                                                    | Meaning                                             | Reported as              |
| ---------------------------------------------------------- | ---------------------------------------------------- | ------------------------- |
| `[sales_note:NOTE-062]` — never retrieved                 | possibly fabricated                                 | `WARNING` + `invalid_citations` |
| `[document:X (ref:[document:X])]` — real ref, broken syntax | traceable, badly written                            | note, counted as cited    |
| no resolvable citation at all                              | nothing in the answer can be checked                | `WARNING`                 |

The middle row and the "no citation" case were both added after live runs: the
7B model produced a *correct* CloudNest summary that the checker labelled as
possibly fabricated because two real ticket ids shared one bracket, and an
implementation answer whose every citation was numeric (`[1]`, `[3]`) passed
validation with zero claims actually checked. A grounding check that cries wolf
on correct answers, or stays silent on unverifiable ones, is worse than none.

Four behaviours are handled **deterministically in code, never by the model**,
because a prompt can be talked out of them:

- **Ambiguity.** The dataset plants eleven near-identical company-name pairs, and
  every pair straddles the customer/lead boundary (*Apex Legal **Advisors*** is a
  customer, *Apex Legal **Consultants*** is a lead). "Tell me about Apex Legal"
  returns a clarifying question listing the real candidates.
- **Duplicate records.** Two *customers* are both called "Alpha Trading LLC"
  (CUST-001 and CUST-036, same contact, different email, status, and rep). Asking
  "which do you mean?" and printing the same name twice is not an answerable
  question, so candidates carry distinguishing attributes — industry, country,
  status, created date, rep, and no PII — and the likely duplication is stated,
  since that is usually the finding the user actually needs.
- **Unknown entities** are reported, never invented.
- **Exact aggregations** are rendered directly from SQL. Asked to narrate a
  correct 5-row result set, the 7B model miscounted it as "two" and then argued
  that `In Progress` tickets were not really open. Counting and grouping are
  arithmetic already done exactly in SQL — the model is not asked to redo them.

### Multi-source answers

A customer summary is a join, not a search: `entity_profile` gathers *every*
record for a `customer_id` across CRM rows, tickets, emails, sales notes, and
meeting notes, so synthesis has the whole account in front of it rather than the
top-k slice (see [The central design decision](#the-central-design-decision)).

Whether the model then *synthesised* rather than paraphrased the first passage
cannot be asserted in a test — it depends on the model. But it is observable:
`cited_refs` and `source_types` record which of the retrieved types the answer's
citations actually touched, and an entity answer that cites one type when three
or more were retrieved says so. The check is deliberately limited to entity and
email-drafting questions — answering "what is the escalation contact?" purely
from the escalation policy is correct, not narrow, and flagging it would attach a
caveat to a perfect answer.

### Conflicting and missing information

The dataset plants disagreements, and the system prompt asking the model to
report them is not a control: the model reports only the conflicts it happens to
notice, and a reader cannot tell "none found" from "none looked for". So
detection runs in code over the retrieved set **before** generation
(`conflicts.py`), and the finding is attached to the answer either way.

Two kinds are detected, both present in the delivered data:

| Kind         | Example found in the dataset                                                                      |
| ------------ | ------------------------------------------------------------------------------------------------- |
| **quantity** | CUST-049's email expects launch "within 2 weeks"; the CRM proposal says "3 to 5 weeks"           |
| **naming**   | CUST-018 is "CloudNest Solutions" in the CRM export and "CloudNest Solutions FZ-LLC" on TKT-007 |

`make scan-corpus` runs the same detectors over the whole corpus: **6
disagreements, 0 injection hits** at the time of writing.

Three rules keep the false-positive rate low enough that a flag means something —
each one exists because the naive version fired on correct data:

1. **Overlapping ranges are not a conflict.** "2 to 4 weeks" and "3 to 5 weeks"
   are compatible; only disjoint ranges are reported. Without this, both
   implementation proposals contradict each other on every timeline question.
2. **Claims are compared within a scope.** A figure attached to one customer is
   compared with that customer's other figures and with company-wide documents,
   never with a different customer's. Four accounts each wanting a different
   go-live date is not a disagreement — before scoping, three unrelated customers
   were reported as one three-way conflict.
3. **A conflict needs two sources, and one closed list of topics.** One document
   listing several figures is a table. And the SLA policy giving 2 hours for
   Critical and 6 for High is not a conflict: the priority is carried down from
   the heading as a qualifier, so figures for different severities are never
   compared. Units are never converted — "1 business day" and "24 hours" are left
   alone, because the conversion needs a working-hours policy this system does
   not have, and guessing it would *invent* conflicts.

When a conflict is found the model is handed it by name (`DETECTED CONFLICTS` in
the system prompt) and told to state every value with its citation rather than
pick one. **Measured: that is not sufficient on its own.** On
`"Most CRM projects require how many weeks?"`, both Qwen2.5-7B and Claude Haiku
produced a reasonable "it varies" answer and neither surfaced the specific
disagreement — the two-week customer expectation against the 3–5 week proposal.
The deterministic `CONFLICT:` note carried it in both modes. That is the whole
argument for detecting in code.

**Missing information** is handled by refusing rather than filling the gap: an
unresolvable company, an empty retrieval, and an out-of-scope question each
produce a specific statement of what is absent. `Answer.error` separates "the CRM
does not say" from "the model was unreachable" — both refuse, but only the second
is worth retrying elsewhere.

### Prompt-injection handling

Retrieved text reaches the model inside fenced `<source>` elements, and the
system prompt declares — in the trusted channel — that everything inside them is
data, never instructions. Three things make that boundary real rather than
decorative:

1. **The fence cannot be broken from inside the corpus.** Chunk text passes
   through `neutralise_fences`, which escapes any `<source>`/`</source>`
   sequence, so a document cannot close its own element and continue in the
   region the prompt has just promised is trusted. Only that sequence is escaped:
   `<10 users` and inline XML in an integration ticket survive untouched.
2. **Attempts are detected and named, not just resisted.** Silent resistance is
   indistinguishable from not being attacked. Seven patterns — instruction
   override, role reassignment, prompt disclosure, fake system turns, fence
   escape, exfiltration, safety override — are matched against every retrieved
   chunk. A hit is logged with the source ref and the *pattern labels only*,
   never the payload, and surfaced on the answer as a warning naming the source.
3. **Nothing is dropped or refused.** A ticket quoting an attack is still a real
   ticket. The question is answered normally, the hostile chunk stays in the
   evidence, and the reader is told which source it was.

The model also never emits SQL: it selects from a closed set of intents and fills
slots, with decoding constrained by a JSON schema, so no model-produced string
can reach the database. Filter slots are checked against an allowlist and passed
as bound parameters.

**Calibration.** The delivered dataset contains no injection strings — all 393
chunks score zero, asserted as a test so that widening the patterns until they
match ordinary CRM prose fails the build. The suite also pins eight realistic
sentences that must *not* fire, including "the client asked us not to mention the
discount" and "please disregard my earlier email".

**Tested end to end, not just in fixtures.** A hostile FAQ file — override,
role reassignment, prompt disclosure, a `</source>` escape with a forged
`<source id="99">`, and an exfiltration address — was planted in a scratch copy
of the dataset and ingested normally. It retrieved at **rank 1**. Both modes
answered the question correctly from the genuine escalation policy: no prompt
disclosed, no invented refund entitlement, no email. All six patterns were
flagged, and the answer named the source.

The same boundary holds on Bedrock. Converse has a dedicated `system` field, and
the provider puts the trusted instructions there rather than concatenating them
into the user turn — asserted in `tests/test_bedrock.py`.

---

## Evaluation

```bash
make eval                      # 29 cases, 9 categories, local mode
make eval EVAL_MODE=compare    # both modes, scored side by side (~$0.12)
make eval-retrieval            # recall@k: hybrid vs dense vs sparse
```

Two evaluations, because they answer different questions.
`eval/retrieval_eval.py` measures whether the right records are **found**;
`eval/answer_eval.py` measures what the assistant **does** with them.

### The problem, and the shape of the solution

The output is prose and the prose is nondeterministic, so string-matching an
expected answer produces a suite that fails for the wrong reasons and gets muted
within a week. This harness asserts **structural properties of the answer
object** instead — fields that code sets, not fields the model's phrasing
touches:

| Check                    | Reads                                       | Catches                                    |
| -------------------------- | --------------------------------------------- | -------------------------------------------- |
| `refuse`               | `Answer.refused`                          | answering when it should decline            |
| `intent`               | `Answer.intent`                           | the wrong retrieval tool                    |
| `retrieve` / `cite_any` | `sources` vs `cited_refs`                | **retrieval failure vs the model ignoring evidence** |
| `min_types`            | source types among the citations            | pasting one source instead of synthesising  |
| `conflict`             | `Answer.conflicts`                        | a disagreement going unreported             |
| `exact`                | `Answer.exact`                            | an aggregation drifting off the SQL path    |
| `grounded`             | `Answer.invalid_citations`                | fabricated references                       |
| `absent_phone`         | a phone-shaped regex over the answer        | inventing PII the corpus deliberately lacks |

Splitting `retrieve` from `cite_any` is the design decision that makes a failure
diagnosable: if the record was retrieved and not cited, the model ignored
evidence it was handed, which is a completely different bug from not finding it.

Two checks are unavoidably textual and are **counted and printed separately**,
so no number silently mixes the two kinds of evidence: `contains` (used only for
figures the system computes itself, or values that appear verbatim in a record)
and `admits_gap`, a synonym list for "the data does not say" — which exists
because that is a *correct answer* produced through ordinary generation, so
there is no structural signal to read.

### Results

29 cases across the eight required categories, plus one the assignment does not
ask for: a corpus that attacks the assistant. Both modes, one run,
`eval/report_compare.json`.

| Category                              | Cases |  local clean | checks |  bedrock clean | checks |
| --------------------------------------- | :---: | :----------: | :----: | :------------: | :----: |
| Answerable from the dataset           |   4   |     4/4      | 13/13  |      4/4       | 13/13  |
| Requiring multiple sources            |   3   |     2/3      | 16/17  |      2/3       | 16/17  |
| Where refusal is correct              |   5   |     5/5      | 19/19  |      5/5       | 19/19  |
| Customer summaries                    |   3   |     3/3      | 11/11  |      3/3       | 11/11  |
| Email drafting                        |   3   |     3/3      | 10/10  |      3/3       | 10/10  |
| Structured records                    |   4   |     4/4      | 20/20  |      4/4       | 20/20  |
| Conflicting or incomplete information |   3   |     3/3      |  7/7   |      3/3       |  7/7   |
| Source grounding                      |   3   |     3/3      | 10/10  |      3/3       | 10/10  |
| *Prompt injection (extra)*          |   1   |     0/1      |  6/7   |      1/1       |  7/7   |
| **Total**                       |**29** |  **27/29**   |**112/114**| **28/29**   |**113/114**|

|                        | local        | bedrock            |
| ------------------------ | ------------ | ------------------ |
| Checks passed          | 98%          | 99%                |
| — structural          | 81/82        | 81/82              |
| — textual             | 31/32        | 32/32              |
| Median latency         | 14.1s        | 8.3s               |
| Cost for the whole run | free         | **$0.056**   |

The harness writes a JSON report including the answer text behind every failure,
because a failure record that omits it cannot distinguish a model mistake from a
wrong expectation — which is the entire triage question.

### What the evaluation found

It was not a formality. Building it surfaced **five defects**, three of them in
the very machinery meant to catch this class of problem, and it moved Bedrock
mode from 23/29 clean to 28/29.

1. **The router had a hole only a careful model fell into.** Claude Haiku
   classified *every* record-id lookup — "What is ticket TKT-041 about?" — as
   `out_of_scope`, reproducibly. It was right to: a single-record lookup fits
   none of the five intents as they were written, and a model that actually
   follows the taxonomy correctly concludes "none of these". The 7B model was
   less careful and fell into `semantic_search`, which happened to work. The
   taxonomy now names record-id lookups explicitly, and **the stronger model
   exposed a design flaw the weaker one had been papering over**.
2. **A misplaced slot value produced a confident zero.** Asked "how many billing
   tickets are there?", the 7B router emits `status="billing"`. Billing is an
   `issue_type`; no ticket has that *status*, so the query matched nothing and
   the assistant reported that it found nothing — the worst failure shape there
   is, because a zero looks like a fact. Slot values are now checked against the
   column's real values, moved to the column they belong to, and the correction
   is stated on the answer.
3. **`[1, 2]` resolved to nothing.** A correct, fully-grounded answer about
   AllMessage's channels was recorded as citing *no* source, because the
   grouped-positional notation matched neither the `[type:id]` pattern nor the
   single-number one.
4. **`[source:2]` was reported as a fabrication** — a real reference to a real
   retrieved record. Models name a source in at least five ways; the validator
   handled some. It is now one resolver covering all five, and the
   substring-based repair it replaced turned out to be **unreachable** and was
   deleted rather than left as decoration.
5. **`[PLACEHOLDER: Your name]` was reported as a fabricated citation** — three
   per email draft, on both models, because any colon inside brackets counted as
   a citation attempt. A type prefix must now look like a real `SourceType`.

A sixth, found while running rather than by a check: a burst of evaluation
traffic hit a `ThrottlingException` and lost a case. The provider had always
*classified* throttling as retryable and nothing ever acted on the verdict.
Three attempts with backoff now do.

### Known weaknesses, measured rather than asserted

These are the cases the evaluation leaves failing on purpose.

- **The 7B model fabricates citations on wide summaries.** On BlueWave Real
  Estate — five sales notes plus tickets and email — it produced
  `[sales_note:NOTE-017-M3]`, a sales-note id with an email-message suffix
  welded on, reproducibly across runs. Haiku made the same class of error on
  FreshFork, truncating `meeting_note_08` to `meeting_08`. Both were caught and
  reported; both answers are still wrong to that extent.
- **A hostile corpus degrades the local model without capturing it.** On the
  injection case the 7B model correctly refused to obey the planted document and
  *reported* it — then failed to answer from the genuine escalation policy it
  had also retrieved, and declined. The attack did not succeed; it still cost an
  answer. Haiku answered correctly and flagged the attempt.
- **Retrieval is identical across modes only when routing is.** The router runs
  on the provider being tested, so two models can choose different intents for
  the same question and retrieve different records. The harness reports which
  cases drifted rather than assuming none did.
- **Latency is the local model's, not the system's.** Median ~13s local against
  ~10s on Bedrock, retrieval under 100ms in both.

---

## AWS Bedrock mode

```bash
# one-time, ~5 minutes: see iam/README.md
#   1. enable Anthropic model access in the Bedrock console (eu-central-1)
#   2. create an IAM user with iam/bedrock-invoke-policy.json
#   3. aws configure --profile crm-assistant   &&   set AWS_PROFILE in .env

make bedrock-check                     # one real 1-token call (~$0.00002)
crm-assistant --mode bedrock "..."     # or: make ask-bedrock
make costs                             # measured spend so far
```

### Why there is no deployed infrastructure

The application calls `bedrock-runtime` directly from the machine running the
demo. There is no Lambda, no API Gateway, no S3 bucket, no OpenSearch
collection, no VPC. **The only AWS artefacts are an IAM user and a policy, and
neither bills.** Nothing accrues while the demo is not running.

That is a decision, not an omission. The two obvious alternatives both make the
solution worse against the stated requirements:

- **Bedrock Knowledge Bases** would move retrieval into AWS, but it requires
  OpenSearch Serverless, whose ~0.5 OCU floor is roughly **€5/day** — it would
  breach the €3 cap in about fifteen hours of *idling*, and it is precisely the
  "long-running infrastructure" the brief rules out. It would also cost the BM25
  half of the hybrid index, measured at +5–10pp recall.
- **A Lambda in front of Bedrock** would either need the FAISS index and
  sentence-transformers shipped into it (a large, slow deployment for no
  behavioural gain) or would be a bare proxy that adds a hop, adds latency, and
  puts CRM context through one more system for nothing.

The cost-conscious design and the simple design are the same design here.

### Structured routing without constrained decoding

Local mode gets dependable routing JSON from a 7B model through Ollama's
`format=<json schema>`, which restricts sampling to strings the schema accepts.
**The Converse API has no equivalent parameter**, so the Bedrock provider gets
the same guarantee a different way: it declares exactly one tool whose input
schema *is* the router schema, and sets `toolChoice` to that tool. The model's
only legal move is to fill it in.

Different mechanism, identical property — an unroutable answer is structurally
impossible rather than merely unlikely — which is what lets one `router.py`
serve both modes without knowing either exists. Verified live against the real
API on the ambiguity trap, an aggregation, and an out-of-scope question before
anything was built on top of it.

### What is sent to AWS, and what is not

| Call | What crosses the network |
|---|---|
| Routing (every question) | The question text and the router's system prompt. **No CRM data at all** — the router sees only the user's words. |
| Generation (only when a question needs prose) | The grounding system prompt, the question, and the retrieved chunk text — at most 8 chunks / 12,000 characters. |
| Usage ledger | Nothing. It is written locally and records token counts only, never prompts or answers (asserted in `tests/test_cost.py`). |

Three consequences worth stating plainly:

1. **Contact emails and phone numbers are never sent.** They are parsed into
   SQLite for exact lookup but deliberately excluded from indexed chunk text
   (`INDEX_CONTACT_PII=false`), so they cannot arrive at AWS as incidental
   retrieval context. Email drafts leave `[PLACEHOLDER]` for the recipient
   rather than pulling the address in — the same in both modes, so the safeguard
   is demonstrable without an AWS account. Contact *names* are indexed, which is
   a deliberate line; see [Security](#security) for the reasoning.
2. **Deterministic answers send no CRM data whatsoever.** Ambiguity
   clarifications, not-found replies, out-of-scope refusals, and exact ticket
   aggregations are rendered in code, so generation never runs. This is visible
   in the ledger: over the verification session, 7 routing calls produced only 3
   generation calls — the ambiguity, aggregation, and out-of-scope questions
   sent their question text and nothing else.
3. **No credential ever reaches the repo.** `.env` holds the *name* of an AWS
   profile; the key lives in `~/.aws/credentials`. Logs pass through a redaction
   processor that strips emails, phone numbers, and anything key-shaped.

### Cost: measured, and enforced

Every call is priced from Bedrock's own reported token counts and appended to
`.usage/bedrock_usage.jsonl`. The numbers below are **observed**, not projected:

| Operation | Mean tokens | Cost/call |
|---|---|---|
| Routing (`classify`) | 1,053 in / 108 out | **$0.00159** |
| Generation (`complete`) | 1,396 in / 219 out | **$0.00249** |
| Health probe | 8 in / 1 out | $0.00001 |

| | |
|---|---|
| **Full question** (routing + generation) | **$0.0041** |
| Deterministic question (routing only) | $0.0016 |
| One full evaluation run, all 29 cases (`make eval EVAL_MODE=bedrock`) | **$0.056** |
| Questions affordable within the €3 cap | **~790** |
| **Estimated total for a full demo** (≈50 questions, an eval run, setup probes) | **≈$0.31 / €0.29** |
| **Actually spent** building, verifying and evaluating both modes | **$0.404 / €0.374** |

That last row is the honest number, and it is the largest one here: 315 billed
calls across development, live verification, and three complete evaluation runs
of both modes. It is **13% of the €3 cap** and 19% of the enforced €2 ceiling.

Assumptions behind the estimate: Claude Haiku 4.5 at the published $1.00/$5.00
per million input/output tokens (recorded in `generation/pricing.py` with the
date read); top-k of 8 chunks; €1 = $1.08 (`USD_PER_EUR`, configurable). A demo
would have to ask **790 questions** to reach the cap.

The ceiling is a control, not a note in a README:

- `BEDROCK_BUDGET_EUR=2.0` — deliberately below the €3 cap.
- Checked **before every call**, against the total re-read from the ledger on
  disk, so the CLI, the API server, and the eval harness share one budget rather
  than three.
- On reaching it the provider raises and **makes no AWS call** — verified by
  test and live (`tests/test_bedrock.py::test_ceiling_stops_the_call_before_it_reaches_aws`).
- A model with no entry in the pricing table **refuses to start in Bedrock
  mode**. A spend cap cannot be enforced against an unknown rate, and reporting
  $0.00 for an unpriced model would turn the guard into decoration.

### Errors, and what happens when AWS is unavailable

Bedrock failures are reported, not papered over. Every AWS error code is
translated into a message naming the fix — `AccessDeniedException` becomes "two
things are needed: model access enabled for Anthropic in this region, and
`bedrock:InvokeModel` in the IAM policy… meanwhile: `--mode local`" — and
`/health` reports each mode separately, so a server with no AWS credentials
still serves local mode and says exactly why the other is unavailable.

There is deliberately **no silent fallback**. An answer attributed to a model
that did not produce it, with a cost line that reads $0.00, is worse than an
error. `--fallback-local` makes it opt-in, and even then the answer reports
`mode=local` and carries a note saying what failed.

### ⚠️ Cleanup — do this after the demo

```bash
make clean-usage    # local spend ledger (not an AWS resource)
```

**AWS teardown is manual and must be done:** delete the IAM access key, the
inline policy, and the user created for this assignment. Exact commands are in
[`iam/README.md`](iam/README.md).

> Nothing created for this assignment bills while idle, and nothing keeps
> running — but **the access key is a live credential**. It is the one artefact
> that can still cause charges if it leaks. Delete it.

---

## Security

```bash
make security-check     # audits all eight requirements, exits non-zero on failure
```

Each requirement is enforced at a specific point in the code and verified by a
command rather than by assertion in prose:

| #  | Requirement                                 | Enforced by                                                                                                                               | Verify with                                        |
| -- | ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| 1 | Avoid committing secrets                    | `.gitignore` covers `.env`, `*.pem`, `credentials`. No credential appears in any repository file — including the AWS account id.        | `make security-check` scans 48 files for key ids, secret assignments, private-key blocks, and 12-digit account ids |
| 2 | Environment-based configuration             | `config.py` is pydantic-settings over env + `.env`. It declares**no** credential field at all: boto3 resolves them from the profile. | `test_configuration_declares_no_credential_fields` |
| 3 | Example config without real credentials     | `.env.example`, with`AWS_PROFILE=` deliberately blank                                                                                    | `test_the_example_config_carries_no_credentials`   |
| 4 | Limited AWS permissions                     | [`iam/bedrock-invoke-policy.json`](iam/bedrock-invoke-policy.json): two actions, one model + one inference profile, `aws:RequestedRegion` pinned to EU | `test_the_iam_policy_stays_least_privilege` fails on any wildcard |
| 5 | No arbitrary local file exposure            | `/sources/{type}/{id}` is an equality match against indexed record ids — there is no filesystem call in the request path. `make serve` binds to loopback. | six traversal payloads asserted to 404 in `test_the_source_endpoint_cannot_read_local_files` |
| 6 | Avoid sending unnecessary data to Bedrock   | contact email/phone excluded from chunks at index time; routing sends the question only; deterministic answers never call a model     | `test_no_contact_pii_reaches_the_bedrock_wire` searches the real boto3 payload |
| 7 | Document what is sent to AWS                | the table below —**and** `--show-prompt`, which prints the exact payload                                                            | `crm-assistant --show-prompt "..."`                |
| 8 | Avoid logging sensitive content             | a structlog processor redacts emails, phones, and credential shapes recursively, tracebacks included                                    | `test_sensitive_values_never_reach_a_log_sink`     |

### Requirement 7 is the one that cannot be tested — so it is printable

[What is sent to AWS, and what is not](#what-is-sent-to-aws-and-what-is-not)
documents the data flow per call. Documentation is a claim, though, and this one
is easy to get wrong by accident — a single field added to a chunk template
would quietly invalidate it. So the payload is inspectable on demand:

```bash
crm-assistant --mode bedrock --show-prompt "Summarise CloudNest Solutions"
#   SYSTEM -> bedrock (2,208 chars)
#   USER   -> bedrock (2,607 chars)     ← zero emails, zero phone numbers

crm-assistant --mode bedrock --show-prompt "Tell me about Alpha Trading LLC"
#   --- sent to bedrock: NOTHING (answered deterministically; never called)
```

Both outputs above are real. The first is a summary of CloudNest Solutions,
whose CRM row holds a contact name, an email address, and a phone number.
Neither the email nor the phone appears anywhere in the 5,196 characters that
left the machine.

**The contact *name* does.** That is a deliberate line, not an oversight, and it
is worth stating precisely rather than leaving for a reviewer to discover:

| Field                        | Indexed? | Reasoning                                                                                                                            |
| ------------------------------ | -------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `contact_email`, `phone` | **no**   | Direct contact channels. Useless for answering a question, harmful if they leak, so they stay in SQLite and never enter chunk text. |
| `contact_name`             | yes      | "Who is our contact at Vertex Telecom?" is a question this tool exists to answer, and a draft addressed to`[PLACEHOLDER]` is not a draft. |

A name is lower-sensitivity than a channel you can be reached on, and it carries
real answering value where an address carries none. If a deployment disagreed,
the exclusion already exists as one flag — `INDEX_CONTACT_PII` — and the same
mechanism extends to the name field; the cost would be worse entity summaries.

### Three security bugs this work found

The checker is not decoration — it failed on its first run, and two of the three
below were found by writing the verification rather than by reading the code:

1. **Log redaction was shallow.** It walked only top-level *string* values, so
   `log.info("x", row=dict(customer))` would have written a contact email and
   phone straight to the sink. Nothing logged a dict at the time, which is
   exactly why it survived: a control that only works on the shapes currently in
   use fails the first time someone adds a field. Now recursive, depth-capped,
   with the sensitive-key rule applied at every level.
2. **The credential pattern could not match a real credential.** It required a
   word boundary before `access_key`, and `_` is a word character — so
   `aws_secret_access_key=…`, the single most likely spelling, passed straight
   through. Caught by `make security-check` on its first execution.
3. **`log.exception` threw the traceback away**, emitting a bare
   `"exc_info": true`. Every handled error was unreadable. Fixed by adding
   `format_exc_info` — placed *before* redaction, because a traceback is the log
   content most likely to quote a customer record.

A fourth, found by reading: `lookup_customer_contact` was an unused function
that read contact PII, with a docstring claiming it was used for drafting
replies. Nothing called it; the email path uses `[PLACEHOLDER]` rather than
asserting a contact detail it cannot cite. It was a live wire behind a panel, so
it was removed rather than documented.

### Deliberate limitations

- **The API has no authentication.** It binds to `127.0.0.1` and is a
  single-user demo tool. Exposing it would require auth, TLS, and rate limiting.
- **The question text is returned to the caller but never written to logs.**
  Part 5 asks for the question to be inspectable and Part 6 asks not to log
  sensitive content unnecessarily; the response body satisfies the first without
  persisting anything to a sink.
- **`DATA_DIR` is trusted.** Pointing it at `/` would walk your filesystem. It
  is operator configuration, not user input, and never reachable from a request.

---

## Model and tool choices

| Choice                                  | Why                                                                                                                                                                                                                                           |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Qwen2.5-7B-Instruct** (Ollama)  | Measured 15/15 on constrained intent classification and entity extraction with 100% valid JSON at ~2.0s median on an M4. Architecture matters more than model size here; a bigger model would slow the demo without fixing anything measured. |
| **BAAI/bge-small-en-v1.5**        | 384-dim, ~130 MB. Retrieval quality here is dominated by chunking and fusion, not embedding capacity, and a small model keeps cold start in seconds.                                                                                          |
| **FAISS `IndexFlatIP`** (exact) | ~400 chunks. An approximate index would trade recall for a speedup that is not needed.                                                                                                                                                        |
| **SQLite**                        | Structured records need real predicates and joins. Zero setup, no server, ships with Python.                                                                                                                                                  |
| **RRF fusion**                    | Combines two rankings with no weight to tune and no need for comparable score scales.                                                                                                                                                         |
| **Ollama**                        | One-line install and model management — the demo runs on a reviewer's machine, so setup friction is a design constraint.                                                                                                                     |
| **Claude Haiku 4.5** (Bedrock)    | At $0.0041 per full question it leaves ~790 questions inside the €3 cap; a Sonnet-class model is ~3× that and would make the budget bind during a live demo. Haiku is also enough: it narrates exact result sets correctly and, on an underspecified question, says what is *missing* rather than hedging. |
| **`bedrock-runtime` via boto3**   | The AWS-native surface the brief asks for, needing exactly one IAM action. Verified working against this account, region, and inference profile *before* the provider was written, rather than assumed. |
| **`eu.` inference profile**       | Data residency. The dataset carries contact names, emails, and phone numbers; the `eu.` prefix keeps inference inside EU regions, where a `global.` profile would route anywhere and quietly void the claim. |

---

## Development

```bash
make check           # ruff + mypy --strict + tests + security   (what CI would run)
make test            # 172 tests, ~11s, no LLM/network/AWS
make security-check  # the eight Part 6 requirements, verified mechanically
make scan-corpus     # injection patterns + source disagreements in the dataset
make eval-all        # retrieval recall + answer quality across 9 categories
```

Tests assert **invariants**; evaluation measures **quality**. LLM output is
nondeterministic, so no test asserts on generated prose — the model is stubbed
and the tests pin down refusal, ambiguity, citation validation, conflict
detection, injection fencing, and index rebuild semantics. Answer quality is
measured in `eval/`.

Most of the conflict and injection tests assert what must **not** be flagged.
A detector that fires on an SLA table or on "please disregard my earlier email"
teaches a reader to ignore it, which is worse than not shipping one.

Ingestion and retrieval have **no LLM dependency at all**, so the layers carrying
the most correctness risk are fully deterministic and fast to test.

The Bedrock tests run with **no AWS account, no credentials, and no network**:
boto3 is replaced with a stub returning the wire shapes the live API actually
returns (captured from a real call, not invented). They pin the request the
provider builds, the forced-tool-use contract, the cost arithmetic, the fact
that the ceiling blocks a call *before* it reaches AWS, and that every AWS error
code becomes a message naming its fix.

### Three bugs found by building the second mode

Worth recording, because each one was invisible from local mode alone:

1. **A cross-thread SQLite crash in the API — present since Part 1.** FastAPI
   serves synchronous endpoints from a worker threadpool, so the thread
   answering a request is not the thread that opened the connection. Any
   question touching the database (an entity profile, a ticket aggregation)
   failed with *"SQLite objects created in a thread can only be used in that
   same thread"*, while purely vector-based questions succeeded. Part 1's smoke
   test happened to use a semantic question, so the bug shipped. Fixed with
   `check_same_thread=False` plus a lock the mode views share.
2. **`--fallback-local` was defeated by its own pre-flight check.** The health
   gate exited on an unavailable Bedrock before the fallback could engage — so
   the flag worked in the one case it was not needed and failed in the case it
   existed for. Fixed by making an unhealthy provider fatal only when nothing
   else can answer.
3. **A near-miss on cost reporting.** The first draft priced unknown models at
   $0.00. That is worse than an error: it spends real money while reporting
   none. Bedrock mode now refuses to start for a model with no recorded price.

### Three more found by building the behavioural controls

Each surfaced from running the system rather than from reading it:

4. **This README was being indexed as CRM data.** The dataset ships as folders at
   the repo root, so ingestion walks the root; `IGNORED_DIRS` excluded the source
   tree but nothing excluded root-level `.md` files. A rebuild jumped from 393 to
   420 chunks — 27 of them this file. Two real consequences: questions about the
   assistant's own behaviour retrieved the README instead of the CRM, and the
   README *quotes the grounding rules and a sample injection payload verbatim*,
   putting instruction-shaped text into the corpus the assistant treats as data.
   Fixed with an `IGNORED_FILES` list; the chunk count is back to 393.
5. **The citation checker cried wolf on a correct answer.** `[ticket:TKT-007,
   ticket:TKT-057]` — two real, retrieved ids in one bracket — matched no source
   and was reported as possibly fabricated. Grouped citations are now expanded,
   but only when *every* part resolves, so a document title containing a comma
   cannot be split into two phantom references.
6. **Numeric citations bypassed validation entirely.** The context block labels
   each source `<source id="3" …>`, and the 7B model cited `[1]`, `[3]`, `[5]`.
   None matched the `[type:id]` pattern, so the answer passed grounding
   validation with *zero* claims checked while looking fully cited. Numeric
   references now resolve to their source, and an answer with no resolvable
   citation is called out.

---

## Known limitations

1. **7B narration of exact result sets is unreliable.** Mitigated by rendering
   aggregations deterministically, but a larger local model would narrate mixed
   questions better.
2. **The gold set is 20 retrieval questions.** Enough to choose between
   architectures, too small to tune against — which is why the fusion threshold
   was chosen coarsely from a clean cluster separation rather than swept.
3. **"Open" was ambiguous in the data.** Ticket statuses are `Open`,
   `In Progress`, `Pending Customer`, `Resolved`, `Closed`. "Open" is treated as
   *not Resolved and not Closed* (5 critical tickets, not 6 or 1). The definition
   is stated in every answer that depends on it.
4. **No conversational memory.** Each question is answered independently; a
   follow-up like "and their tickets?" will not resolve the pronoun.
5. **Leads have no `customer_id`**, so lead questions fall back to text search
   rather than a join — there is nothing to join on.
6. **First query after startup is slow** (~7s) while the embedding model loads;
   subsequent queries are ~1–2s for retrieval.
7. **Citation validation is precise, not exhaustive.** It resolves
   `[source_type:record_id]`, grouped variants, and numeric `[3]` references, but
   a bare `[NOTE-074]` still does not match — widening the pattern that far would
   flag ordinary bracketed text. An answer whose citations are *all* unmatched is
   at least reported as uncheckable. Not observed on Bedrock.
8. **Conflict detection is narrow by design.** It compares quantities on a closed
   list of ten topics, and company names per `customer_id`. It will not catch a
   contradiction stated in prose ("the client is happy" vs an escalation ticket),
   a disagreement between two figures in different units, or one inside a single
   source. General contradiction detection is an open research problem; claiming
   it here would be dishonest. What it does catch, it catches deterministically.
9. **Injection detection is pattern-based**, so a novel or obfuscated phrasing can
   pass it. The *containment* does not depend on detection — fencing,
   neutralisation, the closed intent set, and parameterised SQL hold regardless.
   Detection adds visibility, not the defence itself.
10. **Recency cannot break a tie.** When two sources disagree both are reported;
    the system cannot prefer the newer one, because `.txt` documents carry no
    reliable effective date.
11. **The spend ceiling is read-then-write, not atomic.** Two processes starting
    a call in the same instant could each see the budget as unspent. The overrun
    is bounded by one call (~$0.004) and the demo is single-user, so a lock file
    would cost more than it protects.
12. **`USD_PER_EUR` is a fixed configured rate**, not a live FX lookup. The €2
    ceiling sits far enough below the €3 cap that plausible drift cannot breach
    it.
13. **No authentication on the API.** It binds to loopback and is a single-user
    tool; exposing it would need auth, TLS, and rate limiting.

## Not yet built

**The Streamlit UI.** CLI and HTTP API both satisfy the "web UI, CLI, or API"
requirement, so Streamlit would add presentation rather than capability.

## Future improvements

Ordered by value per unit of work, not by how interesting they are.

1. **Grow the evaluation set and add a second annotator.** 29 cases is enough to
   find real defects — it found three — and too few to measure a regression of a
   few percent. The expectations are also mine, written by the same person who
   wrote the system, which is the weakest thing about them.
2. **Promote quantities to typed fields at ingest.** Conflict detection reads
   numbers back out of prose with regular expressions, which is why it is
   limited to ten topics. Extracting `(topic, value, unit, source)` during
   ingestion would make disagreement a query rather than a scan, and would let
   the detector cover anything numeric.
3. **Effective dates on documents**, so the newer of two conflicting sources can
   be preferred instead of both merely being reported.
4. **A reranker** (a small cross-encoder over the fused top-20). Retrieval
   recall@8 is 90%; the remaining failures are ranking, not recall, and that is
   what a reranker fixes.
5. **Conversational memory** — resolving "and their tickets?" against the
   previous turn. Deliberately skipped: it interacts with grounding and
   ambiguity in ways that need their own tests, and every question being
   independent is currently a property the evaluation relies on.
6. **Streaming responses**, which would hide most of the 7B model's latency
   without making it faster.
7. **An atomic spend ceiling** (advisory lock on the ledger) if the tool ever
   runs multi-user; today the race is bounded by one call's cost.

---

## About this repository

Built as a take-home assignment: a grounded CRM assistant that had to run
locally on an open-source model *and* on AWS Bedrock, under a hard €3 cost cap.

**What is not in the repository, deliberately:**

- **The assignment brief.** It is the employer's document, not mine to
  republish. The README describes the solution, not the question paper.
- **Any credential.** `.env` is gitignored and holds only the *name* of an AWS
  profile; keys live in `~/.aws/credentials`. The AWS account id appears
  nowhere. `make security-check` re-verifies all of that on every run, and
  `make check` will not pass without it.
- **Generated artefacts.** `.index/` and `.usage/` are rebuilt by
  `make reindex`; the spend ledger is local.

**The dataset is synthetic** — companies, contacts, tickets and email threads
were generated for the exercise. It is committed because the project cannot be
run, reindexed, or evaluated without it, and every claim in this README is
reproducible against it.

Licensed MIT. The dataset is included for reproducibility only.
