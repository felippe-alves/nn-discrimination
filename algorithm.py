# Para inicializar e rodar é só fazer:
# model = Model(
#     num_inputs: int,
#     num_agents: int,
#     num_agents_A: int, #já determina o número de agentes B.
#     num_discriminators: float,
#     num_issues: int,
#     intensity_discrimination: float,
#     c0: float,
#     v0: float,
#     m0: float, 
#     num_steps: int,
#     config: int,
#     seed=None,
# )
# model.run()

from itertools import combinations
import numpy as np
import random

from scipy.linalg import norm
from scipy.stats import norm as normal


def normalize_vector(x):
    """Normalize vector to unit length like Fortran normaliza subroutine."""
    norm = np.sqrt(np.sum(x**2))
    return x / norm


def Phi(x):
    """Gaussian cdf of x."""
    return normal.cdf(x)


def G(x):
    """Gaussian pdf of x."""
    return normal.pdf(x)


def Z(x, y):
    """Entropic Dynamics evidence for the Opinion-Distrust behaviors
    modules.
    """
    return Phi(x) + Phi(y) - 2 * Phi(x) * Phi(y)


def F(x, y):
    """Entropic Dynamics modulation function for the weights and (co)variances
    for behavior modules represented by gaussian parameters in the
    Opinion-Distrust model.
    """
    f = (1 - 2 * Phi(y)) * G(x) / Z(x, y)
    ff = -f * (f + x)
    return (f, ff)


def cos_theta(u, v) -> float:
    """Computes the cosine of the angle between two vectors u and v."""
    return np.dot(u, v) / (norm(u) * norm(v))


def h_m(agent, i) -> float:
    """Computes the affective field for agent i."""
    return agent.m[i] / np.sqrt(1 + agent.V[i])


class Agent:
    def __init__(
        self,
        num_inputs: int,
        num_agents: int,
        c0: float,
        v0: float,
        party: str,
        discriminator: int,
        m0: float = 0,
    ):
        self.w = np.random.randn(num_inputs)
        self.w = np.sqrt(1 + c0) * self.w / norm(self.w)
        self.C = c0 * np.eye(num_inputs)
        self.m = np.random.normal(m0, np.sqrt(1 + v0), num_agents)
        self.V = v0 * np.ones(num_agents)
        self.party = party
        self.discriminator = discriminator


class Model:
    def __init__(
        self,
        num_inputs: int,
        num_agents: int,
        num_agents_A: int,
        num_discriminators: float,
        num_issues: int,
        intensity_discrimination: float,
        c0: float,
        v0: float,
        m0: float,
        num_steps: int,
        config: int,
        seed=None,
    ):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.num_inputs = num_inputs
        self.num_agents = num_agents
        self.num_agents_A = num_agents_A
        self.num_issues = num_issues
        self.config = config
        self.discriminators_B = num_discriminators + num_agents // 2

        self.agents = [
            Agent(
                num_inputs,
                num_agents,
                c0,
                v0,
                "A" if i < self.num_agents_A else "B",
                (
                    1
                    if i < num_discriminators
                    else 0 or (i >= self.num_agents_A and i < self.discriminators_B)
                ),
                m0,
            )
            for i in range(num_agents)
        ]

        self.issues = [np.random.randn(num_inputs) for _ in range(num_issues)]
        self.intensity_discrimination = intensity_discrimination
        self.num_steps = num_steps
        self.triplets = list(combinations(range(num_agents), 3))
        self.list_fwm = []

    def ideological_matrix(self) -> np.ndarray:
        rho = np.array(
            [
                [cos_theta(agent1.w, agent2.w) for agent1 in self.agents]
                for agent2 in self.agents
            ]
        )
        return rho

    def affective_matrix(self) -> np.ndarray:
        distrust = np.array(
            [
                [Phi(h_m(agent, i)) for i in range(self.num_agents)]
                for agent in self.agents
            ]
        )

        eta = 1 - 2 * distrust
        np.fill_diagonal(eta, 1)
        return eta

    def bias_matrix(self) -> np.ndarray:
        bias = np.zeros((self.num_agents, self.num_agents))
        if self.config == 1:
            for i, receptor in enumerate(self.agents):
                for j, emitter in enumerate(self.agents):
                    d = receptor.discriminator * self.intensity_discrimination
                    if receptor.party == "A" and emitter.party == "A":
                        bias[i, j] = -d

        if self.config == 2:
            for i, receptor in enumerate(self.agents):
                for j, emitter in enumerate(self.agents):
                    d = receptor.discriminator * self.intensity_discrimination
                    if receptor.party == "A" and emitter.party == "A":
                        bias[i, j] = -d

                    if receptor.party == "A" and emitter.party == "B":
                        bias[i, j] = d

        if self.config == 3:
            for i, receptor in enumerate(self.agents):
                for j, emitter in enumerate(self.agents):
                    d = receptor.discriminator * self.intensity_discrimination
                    if receptor.party == "A" and emitter.party == "A":
                        bias[i, j] = -d

                    if receptor.party == "A" and emitter.party == "B":
                        bias[i, j] = d

                    if receptor.party == "B" and emitter.party == "A":
                        bias[i, j] = d

        if self.config == 4:
            for i, receptor in enumerate(self.agents):
                for j, emitter in enumerate(self.agents):
                    d = receptor.discriminator * self.intensity_discrimination
                    if receptor.party == "A" and emitter.party == "A":
                        bias[i, j] = -d
                    if receptor.party == "A" and emitter.party == "B":
                        bias[i, j] = d
                    if receptor.party == "B" and emitter.party == "B":
                        bias[i, j] = -d
        if self.config == 5:
            for i, receptor in enumerate(self.agents):
                for j, emitter in enumerate(self.agents):
                    d = receptor.discriminator * self.intensity_discrimination
                    if receptor.party == "A" and emitter.party == "A":
                        bias[i, j] = -d
                    if receptor.party == "A" and emitter.party == "B":
                        bias[i, j] = d
                    if receptor.party == "B" and emitter.party == "A":
                        bias[i, j] = d
                    if receptor.party == "B" and emitter.party == "B":
                        bias[i, j] = -d

        # bias = np.array(
        #     [
        #         [
        #             (  # for A
        #                 receptor.discriminator * self.intensity_discrimination
        #                 if receptor.party != emitter.party
        #                 else -receptor.discriminator * self.intensity_discrimination
        #             )
        #             for emitter in self.agents
        #         ]
        #         for receptor in self.agents
        #     ]
        # )
        return bias

    def group_matrix(self) -> np.ndarray:
        delta = np.array(
            [[int(i.party == j.party) for i in self.agents]
             for j in self.agents]
        )

        return 2 * delta - 1

    def order_parameters(self):
        count = self.num_agents * (self.num_agents - 1)

        rho = self.ideological_matrix()
        eta = self.affective_matrix()
        group = self.group_matrix()

        mask = ~np.eye(self.num_agents, dtype=bool)
        r_w_mu = np.sum((rho * (eta)) * mask) / count
        r_mu_c = np.sum((group * (eta)) * mask) / count
        r_c_w = np.sum((group * rho) * mask) / count

        return r_w_mu, r_mu_c, r_c_w

    def frustration(self):
        eta = self.affective_matrix()
        rho = self.ideological_matrix()

        balance_affective = np.mean(
            np.array(
                [
                    (
                        eta[i, j] * eta[j, k] * eta[k, i]
                        + eta[i, k] * eta[k, j] * eta[j, i]
                    )
                    / 2
                    for i, j, k in self.triplets
                ]
            )
        )

        balance_ideological = np.mean(
            np.array([rho[i, j] * rho[j, k] * rho[i, k]
                     for i, j, k in self.triplets])
        )
        return balance_affective, balance_ideological

    def interact(self, ith: int, jth: int):
        receptor, emitter = self.agents[ith], self.agents[jth]

        # Randomly choose an issue and compute the emitters opinion.
        issue = random.choice(self.issues)
        issue = issue / norm(issue)
        emitter_opinion = np.sign(
            emitter.w @ issue
        )  # *  np.random.choice([-1, 1], p=[, 0.8])

        gamma_C = np.sqrt(1 + issue @ receptor.C @ issue)
        h_w = (
            emitter_opinion * (receptor.w @ issue) / gamma_C
            - self.bias_matrix()[ith, jth] / gamma_C
        )

        gamma_V = np.sqrt(1 + receptor.V[jth])
        h_m = receptor.m[jth] / gamma_V

        f_w, f_C = F(h_w, h_m)
        f_m, f_V = F(h_m, h_w)
        if ith == 0:
            self.list_fwm.append((f_w, f_C, f_m, f_V, h_w, h_m, gamma_C))

        Cx = receptor.C @ issue
        delta_w = f_w * Cx * emitter_opinion / gamma_C
        delta_C = f_C * np.outer(Cx, Cx) / gamma_C**2

        delta_m = f_m * receptor.V[jth] / gamma_V
        delta_V = f_V * (receptor.V[jth] / gamma_V) ** 2

        receptor.w += delta_w
        receptor.C += delta_C
        receptor.m[jth] += delta_m
        receptor.V[jth] += delta_V

    def step(self):
        pairs = [
            (a, b)
            for a in range(self.num_agents)
            for b in range(self.num_agents)
            if a != b
        ]
        random.shuffle(pairs)

        for ith, jth in pairs:
            self.interact(ith, jth)

    def run(self):
        for _ in range(self.num_steps):
            self.step()
