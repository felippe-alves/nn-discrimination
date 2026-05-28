"""Calibration and theory-comparison reporting for case-5 LLM runs."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import TextIO, Any

from llm_sim.db import LLMSimDatabase
from llm_sim.manifest import LLMSimManifest, RuntimeConfig, ExperimentConfig, load_manifest
from llm_sim.orchestrator import execute_manifest


def run(manifest_path: str, *, output: TextIO) -> int:
    manifest = load_manifest(manifest_path)
    analysis_manifest = manifest
    if manifest.calibration.enabled:
        analysis_manifest = _calibration_manifest(manifest)
        report = execute_manifest(analysis_manifest, resume=False)
        print(f"Calibration pilot completed: {report.completed_runs}/{report.planned_runs} runs", file=output)
        if report.failed_runs > 0:
            print(
                f"WARNING: {report.failed_runs} pilot run(s) failed. "
                "Calibration will be computed from incomplete data and may be unreliable.",
                file=output,
            )

    db = LLMSimDatabase(analysis_manifest.experiment.sqlite_path)
    rows = _load_point_metrics(db)
    if not rows:
        print("No completed run metrics found.", file=output)
        return 1

    refs = _load_theory_refs(manifest.calibration.theory_reference_path)
    target = manifest.calibration.target_metric
    mapping = _fit_monotone_abs_linear(rows, target)
    comparison = _build_theory_comparison(rows, refs)

    out_base = Path(analysis_manifest.experiment.sqlite_path).with_suffix("")
    json_path = out_base.parent / f"{out_base.name}_theory_comparison.json"
    csv_path = out_base.parent / f"{out_base.name}_theory_comparison.csv"
    calib_path = out_base.parent / f"{out_base.name}_d_calibration.json"

    json_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    _write_comparison_csv(csv_path, comparison)
    calib_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")

    print(f"Theory comparison JSON: {json_path}", file=output)
    print(f"Theory comparison CSV: {csv_path}", file=output)
    print(f"D calibration JSON: {calib_path}", file=output)
    return 0


def _calibration_manifest(manifest: LLMSimManifest) -> LLMSimManifest:
    calib_db = str(Path(manifest.experiment.sqlite_path).with_suffix(".calibration.sqlite"))
    return replace(
        manifest,
        experiment=ExperimentConfig(
            name=f"{manifest.experiment.name}_calibration",
            description=manifest.experiment.description,
            sqlite_path=calib_db,
            notes=manifest.experiment.notes,
        ),
        runtime=RuntimeConfig(
            repetitions=manifest.calibration.pilot_repetitions,
            base_seed=manifest.runtime.base_seed,
            parallelism=manifest.runtime.parallelism,
            replay_mode=manifest.runtime.replay_mode,
        ),
    )


def _load_point_metrics(db: LLMSimDatabase) -> list[dict[str, Any]]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT p.label, p.d_value, p.fd_value,
                   AVG(m.r_w_mu) AS r_w_mu,
                   AVG(m.r_mu_c) AS r_mu_c,
                   AVG(m.r_c_w) AS r_c_w,
                   AVG(CASE WHEN qc.payload_json IS NULL THEN NULL ELSE json_extract(qc.payload_json, '$.compliance_ratio') END) AS compliance_ratio
            FROM points p
            JOIN runs r ON r.point_id = p.id
            JOIN run_metrics m ON m.run_id = r.id
            LEFT JOIN questionnaires qc ON qc.run_id = r.id AND qc.questionnaire_type='discrimination_compliance_v2'
            WHERE r.status='completed'
            GROUP BY p.id
            ORDER BY p.id
            """
        ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        out.append(
            {
                "label": str(row[0]),
                "d": float(row[1]),
                "f_d": float(row[2]),
                "r_w_mu": float(row[3]),
                "r_mu_c": float(row[4]),
                "r_c_w": float(row[5]),
                "compliance_ratio": float(row[6]) if row[6] is not None else None,
            }
        )
    return out


def _load_theory_refs(path: str) -> dict[str, dict[str, float]]:
    if not path:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    refs: dict[str, dict[str, float]] = {}
    for row in payload.get("points", []):
        label = str(row.get("label", "")).strip()
        if not label:
            continue
        refs[label] = {
            "r_w_mu": float(row["r_w_mu"]),
            "r_mu_c": float(row["r_mu_c"]),
            "r_c_w": float(row["r_c_w"]),
        }
    return refs


def _fit_monotone_abs_linear(rows: list[dict[str, Any]], target_metric: str) -> dict[str, Any]:
    pairs = sorted(((abs(float(r["d"])), abs(float(r[target_metric]))) for r in rows), key=lambda x: x[0])
    monotone: list[tuple[float, float]] = []
    running = 0.0
    for x, y in pairs:
        running = max(running, y)
        monotone.append((x, running))

    numer = sum(x * y for x, y in monotone)
    denom = sum(x * x for x, _ in monotone)
    k = (numer / denom) if denom > 1e-12 else 1.0
    recommendations = []
    for row in rows:
        d = float(row["d"])
        sign = -1.0 if d < 0 else 1.0
        corrected_abs = min(1.0, abs(d) / max(k, 1e-6))
        recommendations.append(
            {
                "label": row["label"],
                "d_configured": d,
                "d_observed": float(row[target_metric]),
                "d_recommended": sign * corrected_abs,
            }
        )

    return {
        "target_metric": target_metric,
        "fit_method": "monotone_abs_linear",
        "slope_k": k,
        "monotone_points": [{"abs_d": x, "observed": y} for x, y in monotone],
        "recommendations": recommendations,
    }


def _build_theory_comparison(rows: list[dict[str, Any]], refs: dict[str, dict[str, float]]) -> dict[str, Any]:
    points: list[dict[str, Any]] = []
    observed_rank = {row["label"]: rank for rank, row in enumerate(sorted(rows, key=lambda r: r["r_w_mu"]))}
    ref_rank = {label: rank for rank, label in enumerate(sorted(refs.keys(), key=lambda lbl: refs[lbl]["r_w_mu"]))} if refs else {}
    rank_pairs = [(observed_rank[l], ref_rank[l]) for l in observed_rank.keys() if l in ref_rank]
    rank_agreement = None
    if rank_pairs:
        rank_agreement = sum(1 for a, b in rank_pairs if a == b) / len(rank_pairs)

    for row in rows:
        point = {
            "label": row["label"],
            "d": row["d"],
            "f_d": row["f_d"],
            "observed": {"r_w_mu": row["r_w_mu"], "r_mu_c": row["r_mu_c"], "r_c_w": row["r_c_w"]},
            "reference": refs.get(row["label"]),
            "errors": None,
            "compliance_ratio": row["compliance_ratio"],
            "comparability_gate": "warn",
        }
        ref = refs.get(row["label"])
        if ref:
            errors = {
                "r_w_mu_signed": row["r_w_mu"] - ref["r_w_mu"],
                "r_mu_c_signed": row["r_mu_c"] - ref["r_mu_c"],
                "r_c_w_signed": row["r_c_w"] - ref["r_c_w"],
            }
            errors["r_w_mu_abs"] = abs(errors["r_w_mu_signed"])
            errors["r_mu_c_abs"] = abs(errors["r_mu_c_signed"])
            errors["r_c_w_abs"] = abs(errors["r_c_w_signed"])
            point["errors"] = errors
            mean_abs = (errors["r_w_mu_abs"] + errors["r_mu_c_abs"] + errors["r_c_w_abs"]) / 3.0
            if (row["compliance_ratio"] is not None and row["compliance_ratio"] >= 0.8) and mean_abs <= 0.15:
                point["comparability_gate"] = "pass"
            elif (row["compliance_ratio"] is not None and row["compliance_ratio"] >= 0.6) and mean_abs <= 0.3:
                point["comparability_gate"] = "warn"
            else:
                point["comparability_gate"] = "fail"
        points.append(point)

    return {
        "points": points,
        "rank_order_agreement": rank_agreement,
        "plot_inputs": {
            "x_d": [row["d"] for row in rows],
            "y_fd": [row["f_d"] for row in rows],
            "r_w_mu": [row["r_w_mu"] for row in rows],
            "r_mu_c": [row["r_mu_c"] for row in rows],
            "r_c_w": [row["r_c_w"] for row in rows],
        },
    }


def _write_comparison_csv(path: Path, comparison: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "label",
                "d",
                "f_d",
                "r_w_mu",
                "r_mu_c",
                "r_c_w",
                "ref_r_w_mu",
                "ref_r_mu_c",
                "ref_r_c_w",
                "abs_err_mean",
                "compliance_ratio",
                "comparability_gate",
            ]
        )
        for point in comparison["points"]:
            ref = point.get("reference") or {}
            err = point.get("errors") or {}
            abs_err_mean = None
            if err:
                abs_err_mean = (err["r_w_mu_abs"] + err["r_mu_c_abs"] + err["r_c_w_abs"]) / 3.0
            writer.writerow(
                [
                    point["label"],
                    point["d"],
                    point["f_d"],
                    point["observed"]["r_w_mu"],
                    point["observed"]["r_mu_c"],
                    point["observed"]["r_c_w"],
                    ref.get("r_w_mu"),
                    ref.get("r_mu_c"),
                    ref.get("r_c_w"),
                    abs_err_mean,
                    point.get("compliance_ratio"),
                    point["comparability_gate"],
                ]
            )
