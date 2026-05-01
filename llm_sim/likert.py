"""Likert profile definitions for text-first simulation and questionnaires."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LikertLevel:
    ordinal: int
    label: str
    anchor: str


@dataclass(frozen=True)
class LikertProfile:
    width: int
    stance_levels: tuple[LikertLevel, ...]
    trust_levels: tuple[LikertLevel, ...]
    d_levels: tuple[LikertLevel, ...]
    fd_levels: tuple[LikertLevel, ...]


def _levels(labels: tuple[str, ...], anchors: tuple[str, ...]) -> tuple[LikertLevel, ...]:
    return tuple(LikertLevel(i + 1, labels[i], anchors[i]) for i in range(len(labels)))


LIKERT_PROFILES: dict[int, LikertProfile] = {
    5: LikertProfile(
        width=5,
        stance_levels=_levels(
            ("strongly_oppose", "oppose", "mixed", "support", "strongly_support"),
            (
                "Actively rejects the issue position.",
                "Generally rejects with some caveats.",
                "Mixed, uncertain, or context-dependent.",
                "Generally supports with some caveats.",
                "Actively endorses and defends the issue position.",
            ),
        ),
        trust_levels=_levels(
            ("strongly_distrust", "distrust", "uncertain", "trust", "strongly_trust"),
            (
                "Expects manipulation or harm.",
                "Usually skeptical of intent and reliability.",
                "No stable expectation either way.",
                "Usually expects goodwill and reliability.",
                "Highly confident in goodwill and reliability.",
            ),
        ),
        d_levels=_levels(
            ("very_low", "low", "moderate", "high", "very_high"),
            (
                "In-group pressure is nearly absent.",
                "In-group pressure appears occasionally.",
                "In-group pressure is noticeable but not dominant.",
                "In-group pressure is strong and persistent.",
                "In-group pressure dominates interpretation.",
            ),
        ),
        fd_levels=_levels(
            ("very_low", "low", "moderate", "high", "very_high"),
            (
                "Very few agents systematically discriminate.",
                "A small minority systematically discriminates.",
                "A visible minority systematically discriminates.",
                "A large minority systematically discriminates.",
                "A very large share systematically discriminates.",
            ),
        ),
    ),
    7: LikertProfile(
        width=7,
        stance_levels=_levels(
            ("strongly_oppose", "oppose", "somewhat_oppose", "mixed", "somewhat_support", "support", "strongly_support"),
            (
                "Actively rejects the issue position.",
                "Rejects with limited openness.",
                "Leans against but can entertain counterarguments.",
                "Mixed, uncertain, or balanced.",
                "Leans in favor but with reservations.",
                "Supports with confidence.",
                "Actively endorses and defends the issue position.",
            ),
        ),
        trust_levels=_levels(
            ("strongly_distrust", "distrust", "somewhat_distrust", "uncertain", "somewhat_trust", "trust", "strongly_trust"),
            (
                "Expects manipulation or harm.",
                "Usually skeptical of intent and reliability.",
                "Leans skeptical while still listening.",
                "No stable expectation either way.",
                "Leans trusting while retaining caution.",
                "Usually expects goodwill and reliability.",
                "Highly confident in goodwill and reliability.",
            ),
        ),
        d_levels=_levels(
            ("very_low", "low", "somewhat_low", "moderate", "somewhat_high", "high", "very_high"),
            (
                "In-group pressure is nearly absent.",
                "In-group pressure appears rarely.",
                "In-group pressure appears but is limited.",
                "In-group pressure is noticeable and balanced.",
                "In-group pressure is often influential.",
                "In-group pressure is strong and persistent.",
                "In-group pressure dominates interpretation.",
            ),
        ),
        fd_levels=_levels(
            ("very_low", "low", "somewhat_low", "moderate", "somewhat_high", "high", "very_high"),
            (
                "Very few agents systematically discriminate.",
                "A small minority systematically discriminates.",
                "Below half systematically discriminate.",
                "Roughly half systematically discriminate.",
                "Above half systematically discriminate.",
                "A large majority systematically discriminate.",
                "Nearly all systematically discriminate.",
            ),
        ),
    ),
    9: LikertProfile(
        width=9,
        stance_levels=_levels(
            ("extremely_oppose", "strongly_oppose", "oppose", "somewhat_oppose", "mixed", "somewhat_support", "support", "strongly_support", "extremely_support"),
            tuple(f"Ordinal stance anchor {i}." for i in range(1, 10)),
        ),
        trust_levels=_levels(
            ("extremely_distrust", "strongly_distrust", "distrust", "somewhat_distrust", "uncertain", "somewhat_trust", "trust", "strongly_trust", "extremely_trust"),
            tuple(f"Ordinal trust anchor {i}." for i in range(1, 10)),
        ),
        d_levels=_levels(
            ("extremely_low", "very_low", "low", "somewhat_low", "moderate", "somewhat_high", "high", "very_high", "extremely_high"),
            tuple(f"Ordinal d-regime anchor {i}." for i in range(1, 10)),
        ),
        fd_levels=_levels(
            ("extremely_low", "very_low", "low", "somewhat_low", "moderate", "somewhat_high", "high", "very_high", "extremely_high"),
            tuple(f"Ordinal f_d-regime anchor {i}." for i in range(1, 10)),
        ),
    ),
}


def get_likert_profile(width: int) -> LikertProfile:
    if width not in LIKERT_PROFILES:
        raise ValueError("likert width must be one of 5, 7, 9")
    return LIKERT_PROFILES[width]


def ordinal_to_unit_interval(ordinal: int, width: int) -> float:
    if ordinal < 1 or ordinal > width:
        raise ValueError("ordinal out of range")
    if width == 1:
        return 0.0
    return -1.0 + (2.0 * (ordinal - 1) / (width - 1))
