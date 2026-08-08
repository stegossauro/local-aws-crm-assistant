"""Application configuration.

All settings come from environment variables (or a local .env), never from
hard-coded values, so no credential or account identifier ever reaches the repo.
See .env.example for the documented set.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root = three levels up from this file (src/crm_assistant/config.py).
REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration, populated from the environment."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Data / index locations -------------------------------------------------
    # The dataset ships as folders at the repo root (crm_records/, sales/, ...).
    # Ingestion walks this directory; IGNORED_DIRS below keeps it out of our code.
    data_dir: Path = Field(default=REPO_ROOT)
    index_dir: Path = Field(default=REPO_ROOT / ".index")

    # --- Local mode -------------------------------------------------------------
    ollama_host: str = "http://localhost:11434"
    local_model: str = "qwen2.5:7b-instruct"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # --- Bedrock mode -----------------------------------------------------------
    # eu-central-1 chosen for data residency: the dataset carries contact names,
    # emails and phone numbers, and an EU region is available at equal capability.
    # The "eu." prefix is an EU-only cross-region inference profile, so inference
    # stays inside EU regions; a "global." profile would route anywhere and
    # quietly void that claim.
    aws_region: str = "eu-central-1"
    aws_profile: str | None = None
    bedrock_model_id: str = "eu.anthropic.claude-haiku-4-5-20251001-v1:0"

    # --- Cost control -----------------------------------------------------------
    # The assignment caps the whole demo at EUR 3. The ceiling below is set lower
    # so there is headroom, and it is *enforced*: every Bedrock call checks the
    # running total in the usage ledger first and refuses rather than overspend.
    bedrock_budget_eur: float = 2.0
    # Bedrock publishes prices in USD; the ledger records USD. This rate converts
    # the EUR ceiling into the USD the ledger compares against. Stated as an
    # explicit assumption rather than hidden in a magic number.
    usd_per_eur: float = 1.08
    # Append-only spend log. Deliberately not under .index/, which `make
    # clean-index` deletes -- a spend record that a reindex erases is not a
    # spend record.
    usage_dir: Path = Field(default=REPO_ROOT / ".usage")

    # --- Behaviour --------------------------------------------------------------
    # Which provider generates answers when nothing overrides it: local | bedrock.
    mode: str = "local"
    log_level: str = "INFO"
    # Contact emails and phone numbers are kept in SQLite for exact lookup but
    # excluded from indexed chunk text, so they are never sent to Bedrock as
    # incidental retrieval context. See chunker.render_customer.
    index_contact_pii: bool = False

    @property
    def db_path(self) -> Path:
        """SQLite file holding the structured records and the chunk manifest."""
        return self.index_dir / "crm.db"

    @property
    def usage_log(self) -> Path:
        """Append-only JSONL ledger of every billable Bedrock call."""
        return self.usage_dir / "bedrock_usage.jsonl"

    @property
    def bedrock_budget_usd(self) -> float:
        """The EUR ceiling expressed in the currency Bedrock actually bills in."""
        return self.bedrock_budget_eur * self.usd_per_eur


# Directory names skipped during the dataset walk. Everything not listed here is
# treated as candidate data, which is what makes ingestion layout-agnostic.
IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git", ".venv", "venv", "__pycache__", ".index", ".usage",
        ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules",
        ".idea", ".vscode", "src", "tests", "eval", "iam", ".claude",
    }
)

# Project documentation, which lives beside the dataset because the dataset
# ships as folders at the repo root. Excluded by name because it is *about* the
# assistant rather than data for it, and both of the resulting failures are
# real: this README is 30 KB describing the retrieval design, so "how are
# conflicting sources handled?" retrieved the README instead of the CRM, and it
# quotes the grounding rules and a sample injection payload verbatim, putting
# text that reads as instructions into the corpus the assistant treats as data.
IGNORED_FILES: frozenset[str] = frozenset(
    {"readme.md", "claude.md", "agents.md", "memory.md", "changelog.md",
     "contributing.md", "license.md"}
)

# Only these extensions are considered data. Anything else is ignored silently;
# anything with these extensions that we cannot classify is still ingested as a
# generic document rather than raising -- the assignment requires the system to
# "support future additions without requiring major changes".
DATA_SUFFIXES: frozenset[str] = frozenset({".csv", ".json", ".txt", ".md"})


settings = Settings()
