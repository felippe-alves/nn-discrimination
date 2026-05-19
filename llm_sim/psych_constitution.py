"""Psychological constitution loader and scenario interface.

The constitution is a versioned corpus of literature-derived behavioral principles,
each paired with concrete test scenarios that use the same vocabulary as the TextGrad
battery (trust labels, d_txt, same_group, receptor_discriminator, emitter_stance).

Current runtime_mode is 'offline' for all entries: the corpus is used for calibration
and validation, not injected into agent prompts at runtime. The interface is designed
so that future runtime modes (embedded, critique, evaluator) can be added without
changing the data format.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


RuntimeMode = Literal["offline", "embedded", "critique", "evaluator"]
SimulationLayer = Literal[
    "bias_prior",
    "cd_sentence",
    "trust_coupling",
    "group_identity_anchor",
    "receptor_turn",
    "system_prompt",
]
Expected = Literal["attract", "repel"]


@dataclass(frozen=True)
class Citation:
    authors: str
    year: int
    title: str
    journal: str | None = None
    book: str | None = None
    publisher: str | None = None
    doi: str | None = None
    volume: int | None = None
    issue: int | None = None
    pages: str | None = None
    editors: str | None = None

    def short(self) -> str:
        last_author = self.authors.split(",")[0].strip()
        return f"{last_author} ({self.year})"


@dataclass(frozen=True)
class ScenarioSetup:
    same_group: bool
    receptor_discriminator: bool
    trust: str
    d_txt: int
    emitter_stance: str
    anchor: str  # "none" | "mild" | "strong"


@dataclass(frozen=True)
class ConstitutionScenario:
    id: str
    description: str
    setup: ScenarioSetup
    expected: Expected
    rationale: str


@dataclass(frozen=True)
class ConstitutionEntry:
    id: str
    theory: str
    citation: Citation
    principle: str
    simulation_layer: tuple[SimulationLayer, ...]
    conditions: str
    conflicts_with: tuple[str, ...]
    runtime_mode: RuntimeMode
    scenarios: tuple[ConstitutionScenario, ...]

    def cite(self) -> str:
        return self.citation.short()


@dataclass(frozen=True)
class PsychConstitution:
    version: str
    description: str
    entries: tuple[ConstitutionEntry, ...]

    def by_id(self, entry_id: str) -> ConstitutionEntry:
        for e in self.entries:
            if e.id == entry_id:
                return e
        raise KeyError(entry_id)

    def by_layer(self, layer: SimulationLayer) -> list[ConstitutionEntry]:
        return [e for e in self.entries if layer in e.simulation_layer]

    def by_theory(self, theory_prefix: str) -> list[ConstitutionEntry]:
        """Return entries whose ID starts with the given prefix (e.g. 'SIT', 'CD')."""
        return [e for e in self.entries if e.id.startswith(theory_prefix)]

    def all_scenarios(self) -> list[tuple[ConstitutionEntry, ConstitutionScenario]]:
        return [(entry, sc) for entry in self.entries for sc in entry.scenarios]

    def runtime_entries(self, mode: RuntimeMode) -> list[ConstitutionEntry]:
        return [e for e in self.entries if e.runtime_mode == mode]


def load_constitution(path: str | Path, *, expected_version: str | None = None) -> PsychConstitution:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    version = data["version"]
    if expected_version and version != expected_version:
        raise ValueError(f"Constitution version mismatch: expected {expected_version!r}, got {version!r}")

    entries = []
    for raw in data["entries"]:
        cite_raw = raw["citation"]
        citation = Citation(
            authors=cite_raw["authors"],
            year=cite_raw["year"],
            title=cite_raw["title"],
            journal=cite_raw.get("journal"),
            book=cite_raw.get("book"),
            publisher=cite_raw.get("publisher"),
            doi=cite_raw.get("doi"),
            volume=cite_raw.get("volume"),
            issue=cite_raw.get("issue"),
            pages=cite_raw.get("pages"),
            editors=cite_raw.get("editors"),
        )
        scenarios = []
        for sc_raw in raw.get("scenarios", []):
            setup_raw = sc_raw["setup"]
            setup = ScenarioSetup(
                same_group=setup_raw["same_group"],
                receptor_discriminator=setup_raw["receptor_discriminator"],
                trust=setup_raw["trust"],
                d_txt=setup_raw["d_txt"],
                emitter_stance=setup_raw["emitter_stance"],
                anchor=setup_raw.get("anchor", "none"),
            )
            scenarios.append(
                ConstitutionScenario(
                    id=sc_raw["id"],
                    description=sc_raw["description"],
                    setup=setup,
                    expected=sc_raw["expected"],
                    rationale=sc_raw["rationale"],
                )
            )
        entries.append(
            ConstitutionEntry(
                id=raw["id"],
                theory=raw["theory"],
                citation=citation,
                principle=raw["principle"],
                simulation_layer=tuple(raw["simulation_layer"]),
                conditions=raw["conditions"],
                conflicts_with=tuple(raw.get("conflicts_with", [])),
                runtime_mode=raw.get("runtime_mode", "offline"),
                scenarios=tuple(scenarios),
            )
        )
    return PsychConstitution(
        version=version,
        description=data.get("description", ""),
        entries=tuple(entries),
    )
