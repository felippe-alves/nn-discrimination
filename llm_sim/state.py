"""In-memory state models for LLM agent simulations."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Iterable, Literal

from .scale import validate_scale_value


Group = Literal["A", "B"]


@dataclass(frozen=True)
class AgentIdentity:
    agent_id: int
    group: Group
    discriminator: bool = False


@dataclass(frozen=True)
class MemoryEntry:
    step: int
    receptor_id: int
    emitter_id: int
    issue_id: str
    summary: str


@dataclass
class AgentState:
    identity: AgentIdentity
    issue_stances: dict[str, float]
    trust_out: dict[int, float]
    memory_window: int
    memory: Deque[MemoryEntry] = field(init=False)

    def __post_init__(self) -> None:
        self.memory = deque(maxlen=self.memory_window)
        for issue_id, value in list(self.issue_stances.items()):
            self.issue_stances[issue_id] = validate_scale_value(value, field=f"issue_stances[{issue_id}]")
        for agent_id, value in list(self.trust_out.items()):
            self.trust_out[agent_id] = validate_scale_value(value, field=f"trust_out[{agent_id}]")

    @property
    def agent_id(self) -> int:
        return self.identity.agent_id

    @property
    def group(self) -> Group:
        return self.identity.group

    @property
    def discriminator(self) -> bool:
        return self.identity.discriminator

    def remember(self, entry: MemoryEntry) -> None:
        self.memory.append(entry)


def build_agent_identities(
    *,
    num_agents: int,
    num_agents_A: int,
    num_discriminators: int,
) -> list[AgentIdentity]:
    if num_agents_A > num_agents:
        raise ValueError("`num_agents_A` must be <= `num_agents`.")
    if num_discriminators < 0:
        raise ValueError("`num_discriminators` must be non-negative.")

    identities: list[AgentIdentity] = []
    a_discriminators = min(num_discriminators, num_agents_A)
    b_count = num_agents - num_agents_A
    b_discriminators = min(num_discriminators, b_count)
    for index in range(num_agents):
        agent_id = index + 1
        if index < num_agents_A:
            identities.append(AgentIdentity(agent_id, "A", index < a_discriminators))
        else:
            b_index = index - num_agents_A
            identities.append(AgentIdentity(agent_id, "B", b_index < b_discriminators))
    return identities


def initial_trust(agent_ids: Iterable[int], self_id: int) -> dict[int, float]:
    return {agent_id: (1.0 if agent_id == self_id else 0.0) for agent_id in agent_ids}


def build_population(
    *,
    identities: Iterable[AgentIdentity],
    issue_ids: Iterable[str],
    memory_window: int,
    default_stance: float = 0.0,
) -> list[AgentState]:
    identity_list = list(identities)
    all_ids = [identity.agent_id for identity in identity_list]
    stances = {issue_id: validate_scale_value(default_stance, field="default_stance") for issue_id in issue_ids}
    return [
        AgentState(
            identity=identity,
            issue_stances=dict(stances),
            trust_out=initial_trust(all_ids, identity.agent_id),
            memory_window=memory_window,
        )
        for identity in identity_list
    ]
