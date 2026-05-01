import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import algorithm


def write_matrix(path: Path, matrix):
    np.savetxt(path, np.asarray(matrix), fmt="%.18e", delimiter="\t")


def main(output_dir: str):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    params = dict(
        num_inputs=3,
        num_agents=4,
        num_agents_A=2,
        num_discriminators=1,
        num_issues=2,
        intensity_discrimination=0.25,
        c0=1.0,
        v0=1.0,
        m0=0.0,
        num_steps=1,
        config=5,
        seed=17,
    )

    random.seed(params["seed"])
    np.random.seed(params["seed"])
    model = algorithm.Model(**params)

    pairs = [(a, b) for a in range(model.num_agents) for b in range(model.num_agents) if a != b]
    random.shuffle(pairs)
    issue_indices = [random.randrange(model.num_issues) for _ in pairs]

    weights = np.vstack([agent.w for agent in model.agents])
    mistrust_means = np.vstack([agent.m for agent in model.agents])
    mistrust_vars = np.vstack([agent.V for agent in model.agents])
    issues = np.vstack(model.issues)
    discriminators = np.array([int(bool(agent.discriminator)) for agent in model.agents], dtype=int)
    parties = "\n".join(agent.party for agent in model.agents)
    schedules = np.array([[a + 1, b + 1, issue_index + 1] for (a, b), issue_index in zip(pairs, issue_indices)], dtype=int)

    write_matrix(out / "weights.tsv", weights)
    write_matrix(out / "mistrust_means.tsv", mistrust_means)
    write_matrix(out / "mistrust_vars.tsv", mistrust_vars)
    write_matrix(out / "issues.tsv", issues)
    write_matrix(out / "schedule.tsv", schedules)
    write_matrix(out / "discriminators.tsv", discriminators.reshape(-1, 1))
    (out / "parties.txt").write_text(parties + "\n", encoding="utf-8")

    for idx, agent in enumerate(model.agents, start=1):
        write_matrix(out / f"covariance_{idx}.tsv", agent.C)

    for (a, b), issue_index in zip(pairs, issue_indices):
        receptor = model.agents[a]
        emitter = model.agents[b]
        issue = model.issues[issue_index] / np.linalg.norm(model.issues[issue_index])
        emitter_opinion = np.sign(emitter.w @ issue)
        gamma_C = np.sqrt(1 + issue @ receptor.C @ issue)
        h_w = emitter_opinion * (receptor.w @ issue) / gamma_C - model.bias_matrix()[a, b] / gamma_C
        gamma_V = np.sqrt(1 + receptor.V[b])
        h_m = receptor.m[b] / gamma_V
        f_w, f_C = algorithm.F(h_w, h_m)
        f_m, f_V = algorithm.F(h_m, h_w)
        Cx = receptor.C @ issue
        receptor.w += f_w * Cx * emitter_opinion / gamma_C
        receptor.C += f_C * np.outer(Cx, Cx) / gamma_C**2
        receptor.m[b] += f_m * receptor.V[b] / gamma_V
        receptor.V[b] += f_V * (receptor.V[b] / gamma_V) ** 2

    order = model.order_parameters()
    frustration = model.frustration()
    write_matrix(out / "expected_order.tsv", np.asarray(order).reshape(1, -1))
    write_matrix(out / "expected_frustration.tsv", np.asarray(frustration).reshape(1, -1))


if __name__ == "__main__":
    main(sys.argv[1])
