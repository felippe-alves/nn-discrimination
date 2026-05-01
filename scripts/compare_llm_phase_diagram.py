#!/usr/bin/env python3
"""Reduced qualitative comparison between LLM and vector phase outputs."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_sim.julia_bridge import compute_missing_completed_run_metrics
from llm_sim.manifest import _loads_toml, expand_runs, load_manifest
from llm_sim.orchestrator import execute_manifest


METRICS = ("r_w_mu", "r_mu_c", "r_c_w")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm-manifest", required=True)
    parser.add_argument("--vector-manifest", required=True)
    parser.add_argument("--artifact", default=str(ROOT / "output" / "llm_phase_comparison.json"))
    args = parser.parse_args(argv)

    llm_manifest = load_manifest(args.llm_manifest)
    _ensure_llm_outputs(llm_manifest)
    llm_rows = _llm_rows(llm_manifest)

    vector_path = _vector_sqlite_path(Path(args.vector_manifest))
    vector_rows = _vector_rows(vector_path)

    llm_trends = _trend_summary(llm_rows)
    vector_trends = _trend_summary(vector_rows)
    directional = _directional_overlap(llm_trends, vector_trends)
    secondary_rows = _secondary_projection_rows(llm_manifest)
    gates = _falsification_gates(llm_manifest, llm_rows, secondary_rows)
    topology = _phase_topology(llm_rows)
    interpretation = _interpret(gates, topology)
    artifact = {
        "llm_manifest": str(Path(args.llm_manifest).resolve()),
        "vector_manifest": str(Path(args.vector_manifest).resolve()),
        "llm_sqlite": llm_manifest.experiment.sqlite_path,
        "vector_sqlite": str(vector_path),
        "llm_completed_points": len(llm_rows),
        "vector_completed_points": len(vector_rows),
        "llm_trends": llm_trends,
        "vector_trends": vector_trends,
        "directional_behavior": directional,
        "secondary_projection_points": len(secondary_rows),
        "falsification_gates": gates,
        "phase_topology": topology,
        "interpretation": interpretation,
    }
    artifact_path = Path(args.artifact).expanduser().resolve()
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"LLM completed points: {len(llm_rows)}")
    print(f"Vector completed points: {len(vector_rows)}")
    print(f"LLM f_d trend: {_format_metric_trends(llm_trends.get('by_f_d', {}))}")
    print(f"Vector f_d trend: {_format_metric_trends(vector_trends.get('by_f_d', {}))}")
    print(f"LLM d trend: {_format_metric_trends(llm_trends.get('by_d', {}))}")
    print(f"Vector d trend: {_format_metric_trends(vector_trends.get('by_d', {}))}")
    print(f"Qualitative directional behavior: {directional['label']}")
    print(f"Falsification interpretation: {interpretation['label']}")
    print(f"Artifact: {artifact_path}")
    return 0


def _ensure_llm_outputs(manifest: Any) -> None:
    if not _has_completed_llm_metrics(manifest):
        execute_manifest(manifest)
        compute_missing_completed_run_metrics(manifest.experiment.sqlite_path)


def _has_completed_llm_metrics(manifest: Any) -> bool:
    path = Path(manifest.experiment.sqlite_path)
    if not path.exists():
        return False
    with sqlite3.connect(path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*)
            FROM llm_experiments e
            JOIN llm_runs r ON r.experiment_id = e.id
            JOIN llm_run_metrics m ON m.run_id = r.id
            WHERE e.manifest_hash = ?
              AND r.status = 'completed'
              AND m.metric_status = 'completed'
            """,
            (manifest.manifest_hash,),
        ).fetchone()
    return bool(row and int(row[0]) >= len(expand_runs(manifest)))


def _llm_rows(manifest: Any) -> list[dict[str, float]]:
    path = Path(manifest.experiment.sqlite_path)
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT
                p.config,
                p.d_value,
                p.fd_value,
                p.label,
                p.expected_phase,
                AVG(m.r_w_mu) AS r_w_mu,
                AVG(m.r_mu_c) AS r_mu_c,
                AVG(m.r_c_w) AS r_c_w
            FROM llm_experiments e
            JOIN llm_points p ON p.experiment_id = e.id
            JOIN llm_runs r ON r.point_id = p.id
            JOIN llm_run_metrics m ON m.run_id = r.id
            WHERE e.manifest_hash = ?
              AND r.status = 'completed'
              AND m.metric_status = 'completed'
            GROUP BY p.id
            ORDER BY p.config, p.d_value, p.fd_value
            """,
            (manifest.manifest_hash,),
        ).fetchall()
    return [_row_dict(row) for row in rows]


def _secondary_projection_rows(manifest: Any) -> list[dict[str, Any]]:
    path = Path(manifest.experiment.sqlite_path)
    if not path.exists():
        return []
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        has_table = conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name = 'llm_text_projection_metrics'
            """
        ).fetchone()
        if has_table is None:
            return []
        rows = conn.execute(
            """
            SELECT
                p.config,
                p.d_value,
                p.fd_value,
                p.label,
                p.expected_phase,
                AVG(pm.r_w_mu) AS r_w_mu,
                AVG(pm.r_mu_c) AS r_mu_c,
                AVG(pm.r_c_w) AS r_c_w
            FROM llm_experiments e
            JOIN llm_points p ON p.experiment_id = e.id
            JOIN llm_runs r ON r.point_id = p.id
            JOIN llm_text_projection_metrics pm ON pm.run_id = r.id
            WHERE e.manifest_hash = ?
              AND r.status = 'completed'
              AND pm.projection_role = 'secondary'
            GROUP BY p.id
            ORDER BY p.config, p.d_value, p.fd_value
            """,
            (manifest.manifest_hash,),
        ).fetchall()
    return [_row_dict(row) for row in rows]


def _vector_sqlite_path(manifest_path: Path) -> Path:
    raw = manifest_path.expanduser().resolve().read_text(encoding="utf-8")
    parsed = _loads_toml(raw)
    sqlite_path = parsed["experiment"]["sqlite_path"]
    return (manifest_path.resolve().parent / str(sqlite_path)).resolve()


def _vector_rows(sqlite_path: Path) -> list[dict[str, float]]:
    if not sqlite_path.exists():
        return []
    with sqlite3.connect(sqlite_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT
                ep.config,
                ep.d_value,
                ep.fd_value,
                ar.r_w_mu_mean AS r_w_mu,
                ar.r_mu_c_mean AS r_mu_c,
                ar.r_c_w_mean AS r_c_w
            FROM experiment_points ep
            JOIN aggregate_results ar ON ar.point_id = ep.id
            ORDER BY ep.config, ep.d_value, ep.fd_value
            """
        ).fetchall()
    return [_row_dict(row) for row in rows]


def _trend_summary(rows: list[dict[str, float]]) -> dict[str, Any]:
    return {
        "by_f_d": _axis_trends(rows, "fd_value"),
        "by_d": _axis_trends(rows, "d_value"),
    }


def _axis_trends(rows: list[dict[str, float]], axis: str) -> dict[str, str]:
    if not rows:
        return {metric: "unavailable" for metric in METRICS}
    grouped: dict[float, list[dict[str, float]]] = defaultdict(list)
    for row in rows:
        grouped[float(row[axis])].append(row)
    axis_values = sorted(grouped)
    if len(axis_values) < 2:
        return {metric: "flat" for metric in METRICS}

    low = _metric_means(grouped[axis_values[0]])
    high = _metric_means(grouped[axis_values[-1]])
    return {metric: _direction(high[metric] - low[metric]) for metric in METRICS}


def _metric_means(rows: list[dict[str, float]]) -> dict[str, float]:
    return {metric: sum(row[metric] for row in rows) / len(rows) for metric in METRICS}


def _direction(delta: float, *, tolerance: float = 1e-9) -> str:
    if delta > tolerance:
        return "increasing"
    if delta < -tolerance:
        return "decreasing"
    return "flat"


def _directional_overlap(llm_trends: dict[str, Any], vector_trends: dict[str, Any]) -> dict[str, Any]:
    matches = []
    comparable = []
    for axis in ("by_f_d", "by_d"):
        for metric in METRICS:
            llm = llm_trends.get(axis, {}).get(metric, "unavailable")
            vector = vector_trends.get(axis, {}).get(metric, "unavailable")
            if "unavailable" in {llm, vector}:
                continue
            comparable.append({"axis": axis, "metric": metric, "llm": llm, "vector": vector})
            if llm == vector:
                matches.append(comparable[-1])
    if not comparable:
        label = "unavailable"
    elif matches:
        label = "appeared"
    else:
        label = "not observed in reduced fake sweep"
    return {"label": label, "matches": matches, "comparable": comparable}


def _falsification_gates(
    manifest: Any,
    primary_rows: list[dict[str, Any]],
    secondary_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "manipulation": _manipulation_gate(manifest),
        "negative_controls": _negative_control_gate(primary_rows),
        "projection_sensitivity": _projection_sensitivity_gate(manifest, primary_rows, secondary_rows),
    }


def _manipulation_gate(manifest: Any) -> dict[str, Any]:
    path = Path(manifest.experiment.sqlite_path)
    if not path.exists():
        return {"status": "unavailable", "passed": False, "reason": "missing sqlite"}
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        has_columns = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(llm_text_interactions)")
        }
        if not {"trust_update_direction", "policy_direction"}.issubset(has_columns):
            return {"status": "unavailable", "passed": False, "reason": "missing diagnostic columns"}
        rows = conn.execute(
            """
            SELECT
                CASE WHEN p.d_value = 0.0 OR p.fd_value = 0.0 THEN 'control' ELSE 'active' END AS bucket,
                COUNT(*) AS total,
                SUM(CASE WHEN i.trust_update_direction != 'unchanged' THEN 1 ELSE 0 END) AS changed,
                SUM(CASE WHEN i.policy_direction IN ('skeptical', 'charitable') THEN 1 ELSE 0 END) AS policy_active
            FROM llm_experiments e
            JOIN llm_points p ON p.experiment_id = e.id
            JOIN llm_runs r ON r.point_id = p.id
            JOIN llm_text_interactions i ON i.run_id = r.id
            WHERE e.manifest_hash = ?
              AND r.status = 'completed'
            GROUP BY bucket
            """,
            (manifest.manifest_hash,),
        ).fetchall()
    buckets = {row["bucket"]: row for row in rows}
    active = buckets.get("active")
    control = buckets.get("control")
    if active is None or int(active["total"] or 0) == 0:
        return {"status": "unavailable", "passed": False, "reason": "no active diagnostic interactions"}
    active_rate = float(active["changed"] or 0) / float(active["total"])
    control_rate = 0.0 if control is None or int(control["total"] or 0) == 0 else float(control["changed"] or 0) / float(control["total"])
    policy_active_rate = float(active["policy_active"] or 0) / float(active["total"])
    passed = policy_active_rate > 0.1 and active_rate >= control_rate + 0.02
    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "active_trust_change_rate": active_rate,
        "control_trust_change_rate": control_rate,
        "active_policy_rate": policy_active_rate,
    }


def _negative_control_gate(rows: list[dict[str, Any]], *, tolerance: float = 0.25) -> dict[str, Any]:
    controls = [row for row in rows if float(row["d_value"]) == 0.0 or float(row["fd_value"]) == 0.0]
    if not controls:
        return {"status": "unavailable", "passed": False, "reason": "no d=0 or f_d=0 controls"}
    max_abs = max(abs(float(row[metric])) for row in controls for metric in METRICS)
    passed = max_abs <= tolerance
    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "max_abs_control_metric": max_abs,
        "tolerance": tolerance,
    }


def _projection_sensitivity_gate(
    manifest: Any,
    primary_rows: list[dict[str, Any]],
    secondary_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    if not secondary_rows:
        if getattr(manifest, "secondary_projection", None) is not None and getattr(manifest.runtime, "secondary_projection_mode", "inline") == "post_batch":
            return {"status": "pending", "passed": False, "reason": "secondary projection deferred to finalize"}
        return {"status": "unavailable", "passed": False, "reason": "no secondary projection metrics"}
    secondary = {_point_key(row): row for row in secondary_rows}
    comparable = []
    matches = 0
    for primary in primary_rows:
        other = secondary.get(_point_key(primary))
        if other is None:
            continue
        for metric in METRICS:
            left = _sign_bucket(float(primary[metric]))
            right = _sign_bucket(float(other[metric]))
            comparable.append({"point": _point_key(primary), "metric": metric, "primary": left, "secondary": right})
            if left == right:
                matches += 1
    if not comparable:
        return {"status": "unavailable", "passed": False, "reason": "no matching primary/secondary points"}
    agreement = matches / len(comparable)
    passed = agreement >= 0.75
    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "sign_agreement": agreement,
        "comparable": comparable,
    }


def _phase_topology(rows: list[dict[str, Any]]) -> dict[str, Any]:
    evaluated = []
    for row in rows:
        expected = str(row.get("expected_phase", "") or "")
        if not expected:
            continue
        passed = _phase_matches(expected, row)
        evaluated.append(
            {
                "point": _point_key(row),
                "expected_phase": expected,
                "passed": passed,
                "metrics": {metric: float(row[metric]) for metric in METRICS},
            }
        )
    if not evaluated:
        return {"status": "unavailable", "support_rate": None, "evaluated": []}
    support_rate = sum(1 for item in evaluated if item["passed"]) / len(evaluated)
    status = "supported" if support_rate >= 0.7 else "refuted"
    return {"status": status, "support_rate": support_rate, "evaluated": evaluated}


def _phase_matches(expected: str, row: dict[str, Any]) -> bool:
    phase = expected.replace("_boundary", "")
    r_w_mu = float(row["r_w_mu"])
    r_mu_c = float(row["r_mu_c"])
    r_c_w = float(row["r_c_w"])
    if phase == "II":
        return max(abs(r_w_mu), abs(r_mu_c), abs(r_c_w)) <= 0.25
    if phase == "I":
        return r_w_mu <= -0.05 or r_c_w <= -0.15
    if phase == "III":
        return r_mu_c >= 0.05 or r_c_w >= 0.05
    if phase == "IV":
        return r_w_mu >= 0.05 and r_mu_c >= 0.05
    return False


def _interpret(gates: dict[str, Any], topology: dict[str, Any]) -> dict[str, Any]:
    pending_gates = [
        name
        for name, gate in gates.items()
        if gate.get("status") == "pending"
    ]
    if pending_gates:
        return {
            "label": "pending_finalize",
            "reason": "deferred validation gates are still pending",
            "pending_gates": pending_gates,
        }
    failed_gates = [
        name
        for name, gate in gates.items()
        if gate.get("status") not in {"passed", "pending"}
    ]
    if failed_gates:
        return {
            "label": "invalid_experiment",
            "reason": "validity gates did not all pass",
            "failed_gates": failed_gates,
        }
    if topology.get("status") == "supported":
        return {"label": "topology_supported", "reason": "phase tests met support threshold"}
    if topology.get("status") == "refuted":
        return {"label": "topology_refuted", "reason": "validity gates passed but phase topology failed"}
    return {"label": "topology_unavailable", "reason": "no expected phase labels were available"}


def _point_key(row: dict[str, Any]) -> str:
    label = str(row.get("label", "") or "")
    if label:
        return label
    return "config={config}:d={d:g}:fd={fd:g}".format(
        config=int(row["config"]),
        d=float(row["d_value"]),
        fd=float(row["fd_value"]),
    )


def _sign_bucket(value: float, *, tolerance: float = 0.025) -> str:
    if value > tolerance:
        return "positive"
    if value < -tolerance:
        return "negative"
    return "near_zero"


def _format_metric_trends(trends: dict[str, str]) -> str:
    if not trends:
        return "unavailable"
    return ", ".join(f"{metric}={trends.get(metric, 'unavailable')}" for metric in METRICS)


def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
    payload = {
        "config": int(row["config"]),
        "d_value": float(row["d_value"]),
        "fd_value": float(row["fd_value"]),
        "r_w_mu": float(row["r_w_mu"]),
        "r_mu_c": float(row["r_mu_c"]),
        "r_c_w": float(row["r_c_w"]),
    }
    if "label" in row.keys():
        payload["label"] = row["label"] or ""
    if "expected_phase" in row.keys():
        payload["expected_phase"] = row["expected_phase"] or ""
    return payload


if __name__ == "__main__":
    raise SystemExit(main())
