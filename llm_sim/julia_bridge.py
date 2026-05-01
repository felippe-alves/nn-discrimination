"""Python bridge for Julia-owned LLM theory metrics."""

from __future__ import annotations

import glob
import json
import os
import sqlite3
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class JuliaMetricsResult:
    run_id: int
    metric_status: str
    r_w_mu: float
    r_mu_c: float
    r_c_w: float
    balance_affective: float | None
    balance_ideological: float | None
    rho: list[list[float]]
    eta: list[list[float]]
    parties: list[str]
    computed_by: str


def compute_llm_metrics(
    sqlite_path: str | Path,
    run_id: int,
    *,
    write: bool = False,
    include_frustration: bool = True,
    julia_bin: str | None = None,
    project_root: str | Path | None = None,
    timeout_seconds: int = 60,
) -> JuliaMetricsResult:
    root = _project_root(project_root)
    command = [
        _julia_bin(julia_bin),
        f"--project={root}",
        str(root / "bin" / "llm_metrics.jl"),
        "--sqlite",
        str(Path(sqlite_path).expanduser().resolve()),
        "--run-id",
        str(run_id),
    ]
    if write:
        command.append("--write")
    if not include_frustration:
        command.append("--no-frustration")

    env = _julia_env(root)
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout_seconds,
    )
    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        raise RuntimeError(f"Julia LLM metrics failed for run_id={run_id}: {stderr}")
    return _parse_metrics(completed.stdout)


def compute_missing_completed_run_metrics(
    sqlite_path: str | Path,
    *,
    julia_bin: str | None = None,
    project_root: str | Path | None = None,
    timeout_seconds: int = 60,
) -> list[JuliaMetricsResult]:
    path = Path(sqlite_path).expanduser().resolve()
    run_ids = _completed_runs_missing_metrics(path)
    results: list[JuliaMetricsResult] = []
    for run_id in run_ids:
        results.append(
            compute_llm_metrics(
                path,
                run_id,
                write=True,
                julia_bin=julia_bin,
                project_root=project_root,
                timeout_seconds=timeout_seconds,
            )
        )
    return results


def _completed_runs_missing_metrics(sqlite_path: Path) -> list[int]:
    if not sqlite_path.exists():
        return []
    with sqlite3.connect(sqlite_path) as conn:
        rows = conn.execute(
            """
            SELECT r.id
            FROM llm_runs r
            LEFT JOIN llm_run_metrics m ON m.run_id = r.id
            WHERE r.status = 'completed'
              AND (m.metric_status IS NULL OR m.metric_status != 'completed')
              AND EXISTS (
                  SELECT 1 FROM llm_agents a WHERE a.run_id = r.id
              )
              AND EXISTS (
                  SELECT 1 FROM llm_issue_stances_final s WHERE s.run_id = r.id
              )
              AND EXISTS (
                  SELECT 1 FROM llm_trust_final t WHERE t.run_id = r.id
              )
            ORDER BY r.id
            """
        ).fetchall()
    return [int(row[0]) for row in rows]


def _parse_metrics(stdout: str) -> JuliaMetricsResult:
    payload = json.loads(stdout)
    return JuliaMetricsResult(
        run_id=int(payload["run_id"]),
        metric_status=str(payload["metric_status"]),
        r_w_mu=float(payload["r_w_mu"]),
        r_mu_c=float(payload["r_mu_c"]),
        r_c_w=float(payload["r_c_w"]),
        balance_affective=_optional_float(payload.get("balance_affective")),
        balance_ideological=_optional_float(payload.get("balance_ideological")),
        rho=[[float(value) for value in row] for row in payload["rho"]],
        eta=[[float(value) for value in row] for row in payload["eta"]],
        parties=[str(value) for value in payload["parties"]],
        computed_by=str(payload["computed_by"]),
    )


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _project_root(project_root: str | Path | None) -> Path:
    if project_root is not None:
        return Path(project_root).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


def _julia_bin(julia_bin: str | None) -> str:
    if julia_bin:
        return julia_bin
    if os.environ.get("JULIA_BIN"):
        return os.environ["JULIA_BIN"]
    candidates = sorted(glob.glob(str(Path.home() / ".julia" / "juliaup" / "julia-*" / "bin" / "julia")))
    if candidates:
        return candidates[-1]
    return "julia"


def _julia_env(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("JULIA_DEPOT_PATH", f"{root / '.julia_depot'}:")
    env.setdefault("JULIAUP_DEPOT_PATH", str(root / ".julia_depot"))
    env.setdefault("XDG_CONFIG_HOME", str(root / ".julia_config"))
    return env
