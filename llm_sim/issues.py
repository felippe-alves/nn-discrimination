"""Issue bank interfaces for the LLM simulator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Issue:
    issue_id: str
    prompt: str


@dataclass(frozen=True)
class IssueBank:
    version: str
    issues: tuple[Issue, ...]

    @property
    def issue_ids(self) -> tuple[str, ...]:
        return tuple(issue.issue_id for issue in self.issues)


class IssueLoader(Protocol):
    def load(self, path: str, *, expected_version: str | None = None) -> IssueBank:
        ...


class JsonIssueLoader:
    """Load a future versioned JSON issue bank."""

    def load(self, path: str, *, expected_version: str | None = None) -> IssueBank:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        version = str(data["version"])
        if expected_version is not None and version != expected_version:
            raise ValueError(f"issue bank version {version!r} did not match {expected_version!r}.")
        issues = tuple(Issue(issue_id=str(item["id"]), prompt=str(item["prompt"])) for item in data["issues"])
        if not issues:
            raise ValueError("issue bank must contain at least one issue.")
        return IssueBank(version=version, issues=issues)


class InMemoryIssueLoader:
    def __init__(self, bank: IssueBank) -> None:
        self.bank = bank

    def load(self, path: str, *, expected_version: str | None = None) -> IssueBank:
        if expected_version is not None and self.bank.version != expected_version:
            raise ValueError(
                f"issue bank version {self.bank.version!r} did not match {expected_version!r}."
            )
        return self.bank
