"""Deterministic ingestion: dataset files -> SQLite + chunk manifest."""

from .pipeline import run

__all__ = ["run"]
