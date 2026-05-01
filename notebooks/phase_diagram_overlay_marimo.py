#!/usr/bin/env python3

import marimo

__generated_with = "0.16.4"
app = marimo.App(width="full")


@app.cell
def _():
    from pathlib import Path
    import hashlib
    import sqlite3
    import time
    import tomllib

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    ROOT = Path(__file__).resolve().parents[1]
    MANIFESTS_DIR = ROOT / "manifests"
    SNAPSHOT_ROOT = Path("/private/tmp/nn-discrimination-marimo")
    METRICS = ("r_w_mu", "r_mu_c", "r_c_w")
    VECTOR_METRIC_COLUMNS = {
        "r_w_mu": "r_w_mu_mean",
        "r_mu_c": "r_mu_c_mean",
        "r_c_w": "r_c_w_mean",
        "balance_affective": "balance_affective_mean",
        "balance_ideological": "balance_ideological_mean",
        "r_w_mu_std": "r_w_mu_std",
        "r_mu_c_std": "r_mu_c_std",
        "r_c_w_std": "r_c_w_std",
        "balance_affective_std": "balance_affective_std",
        "balance_ideological_std": "balance_ideological_std",
    }
    METRIC_LABELS = {
        "r_w_mu": "r_w_mu mean",
        "r_mu_c": "r_mu_c mean",
        "r_c_w": "r_c_w mean",
        "balance_affective": "affective balance mean",
        "balance_ideological": "ideological balance mean",
        "r_w_mu_std": "r_w_mu std",
        "r_mu_c_std": "r_mu_c std",
        "r_c_w_std": "r_c_w std",
        "balance_affective_std": "affective balance std",
        "balance_ideological_std": "ideological balance std",
    }
    DIVERGING_METRICS = {"r_mu_c", "r_c_w", "balance_affective", "balance_ideological"}
    return (
        DIVERGING_METRICS,
        MANIFESTS_DIR,
        METRIC_LABELS,
        Path,
        SNAPSHOT_ROOT,
        VECTOR_METRIC_COLUMNS,
        hashlib,
        mo,
        np,
        pd,
        plt,
        sqlite3,
        time,
        tomllib,
    )


@app.cell
def _(mo):
    mo.md(
        r"""
    # Safe Phase-Diagram Overlay Notebook

    This notebook never plots directly from the live simulation database.

    It first opens the source SQLite database in **read-only** mode, uses SQLite's
    **backup API** to copy a consistent snapshot into `/private/tmp`, closes the live
    connection immediately, and then runs every query against the snapshot with
    `immutable=1`.

    That design avoids long-lived reader transactions against the running simulation,
    so the notebook cannot block writes or interfere with WAL checkpointing after the
    snapshot step completes.
    """
    )
    return


@app.cell
def _(MANIFESTS_DIR, mo):
    manifest_paths = sorted(MANIFESTS_DIR.glob("*.toml"))
    manifest_options = {path.name: str(path) for path in manifest_paths}

    vector_manifest = mo.ui.dropdown(
        options=manifest_options,
        value="phase-diagram.toml",
        label="Vector manifest",
    )
    llm_manifest = mo.ui.dropdown(
        options=manifest_options,
        value="llm_text_refutation_openrouter_optimized.toml",
        label="LLM manifest",
    )

    mo.md("## Manifest Selection")
    vector_manifest
    llm_manifest
    return llm_manifest, vector_manifest


@app.cell
def _(
    Path,
    SNAPSHOT_ROOT,
    hashlib,
    llm_manifest,
    mo,
    sqlite3,
    time,
    tomllib,
    vector_manifest,
):
    def load_manifest(manifest_path: str) -> dict:
        path = Path(manifest_path).expanduser().resolve()
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        experiment = data.get("experiment", {})
        sqlite_path = (path.parent / str(experiment["sqlite_path"])).resolve()
        return {
            "manifest_path": path,
            "manifest_name": path.name,
            "manifest_data": data,
            "sqlite_path": sqlite_path,
            "experiment_name": str(experiment.get("name", path.stem)),
        }

    def cleanup_old_snapshots(snapshot_root: Path, *, max_age_hours: int = 24) -> None:
        if not snapshot_root.exists():
            return
        cutoff = time.time() - max_age_hours * 3600
        for path in snapshot_root.glob("*.sqlite"):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
            except FileNotFoundError:
                pass

    def snapshot_sqlite(source_path: Path, *, tag: str) -> Path:
        if not source_path.exists():
            raise FileNotFoundError(f"SQLite database not found: {source_path}")

        SNAPSHOT_ROOT.mkdir(parents=True, exist_ok=True)
        cleanup_old_snapshots(SNAPSHOT_ROOT)

        digest = hashlib.sha1(str(source_path).encode("utf-8")).hexdigest()[:10]
        snapshot_path = SNAPSHOT_ROOT / f"{tag}-{source_path.stem}-{digest}-{int(time.time() * 1000)}.sqlite"

        source_uri = f"file:{source_path}?mode=ro"
        with sqlite3.connect(source_uri, uri=True, isolation_level=None, timeout=2.0) as source:
            source.execute("PRAGMA query_only = ON")
            source.execute("PRAGMA busy_timeout = 2000")
            with sqlite3.connect(snapshot_path) as destination:
                source.backup(destination)

        return snapshot_path

    def snapshot_meta(manifest_path: str, *, tag: str) -> dict:
        meta = load_manifest(manifest_path)
        snapshot_path = snapshot_sqlite(meta["sqlite_path"], tag=tag)
        meta["snapshot_path"] = snapshot_path
        meta["snapshot_created_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        return meta

    vector_meta = snapshot_meta(vector_manifest.value, tag="vector")
    llm_meta = snapshot_meta(llm_manifest.value, tag="llm")

    mo.md("## Snapshot Status")
    mo.md(
        "\n".join(
            [
                f"- Vector DB snapshot: `{vector_meta['snapshot_path']}`",
                f"- LLM DB snapshot: `{llm_meta['snapshot_path']}`",
                f"- Snapshot time: `{llm_meta['snapshot_created_at']}`",
            ]
        )
    )
    return llm_meta, vector_meta


@app.cell
def _(mo, pd, sqlite3):
    def snapshot_frame(snapshot_path, query: str, params=()):
        uri = f"file:{snapshot_path}?mode=ro&immutable=1"
        with sqlite3.connect(uri, uri=True, timeout=2.0) as conn:
            return pd.read_sql_query(query, conn, params=params)

    def table_columns(snapshot_path, table_name: str) -> set[str]:
        uri = f"file:{snapshot_path}?mode=ro&immutable=1"
        with sqlite3.connect(uri, uri=True, timeout=2.0) as conn:
            return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table_name})")}

    def table_exists(snapshot_path, table_name: str) -> bool:
        frame = snapshot_frame(
            snapshot_path,
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        )
        return not frame.empty

    mo.md("## Snapshot Queries")
    return snapshot_frame, table_columns, table_exists


@app.cell
def _(llm_meta, snapshot_frame, vector_meta):
    vector_experiments = snapshot_frame(
        vector_meta["snapshot_path"],
        """
        SELECT id, name, status, started_at, finished_at
        FROM experiments
        WHERE name = ?
        ORDER BY id DESC
        """,
        (vector_meta["experiment_name"],),
    )

    llm_experiments = snapshot_frame(
        llm_meta["snapshot_path"],
        """
        SELECT id, name, status, started_at, finished_at, manifest_hash
        FROM llm_experiments
        WHERE name = ?
        ORDER BY id DESC
        """,
        (llm_meta["experiment_name"],),
    )
    return llm_experiments, vector_experiments


@app.cell
def _(llm_experiments, mo, vector_experiments):
    if vector_experiments.empty:
        raise ValueError("No matching vector experiments were found in the vector snapshot.")
    if llm_experiments.empty:
        raise ValueError("No matching LLM experiments were found in the LLM snapshot.")

    vector_options = {
        f"#{int(row.id)} | {row.status} | started {row.started_at}": int(row.id)
        for row in vector_experiments.itertuples()
    }
    llm_options = {
        f"#{int(row.id)} | {row.status} | started {row.started_at}": int(row.id)
        for row in llm_experiments.itertuples()
    }

    vector_experiment_id = mo.ui.dropdown(
        options=vector_options,
        value=next(iter(vector_options)),
        label="Vector experiment",
    )
    llm_experiment_id = mo.ui.dropdown(
        options=llm_options,
        value=next(iter(llm_options)),
        label="LLM experiment",
    )

    mo.md("## Experiment Selection")
    vector_experiment_id
    llm_experiment_id
    return llm_experiment_id, vector_experiment_id


@app.cell
def _(snapshot_frame, vector_experiment_id, vector_meta):
    vector_aggregated = snapshot_frame(
        vector_meta["snapshot_path"],
        """
        SELECT
            ep.experiment_id,
            ep.config,
            ep.num_issues,
            ep.d_index,
            ep.d_value,
            ep.fd_index,
            ep.fd_value,
            ep.num_discriminators,
            ar.completed_runs,
            ar.r_w_mu_mean,
            ar.r_w_mu_std,
            ar.r_mu_c_mean,
            ar.r_mu_c_std,
            ar.r_c_w_mean,
            ar.r_c_w_std,
            ar.balance_affective_mean,
            ar.balance_affective_std,
            ar.balance_ideological_mean,
            ar.balance_ideological_std
        FROM aggregate_results ar
        JOIN experiment_points ep ON ep.id = ar.point_id
        WHERE ep.experiment_id = ?
        ORDER BY ep.config, ep.num_issues, ep.d_index, ep.fd_index
        """,
        (vector_experiment_id.value,),
    )

    if vector_aggregated.empty:
        raise ValueError("No vector aggregate rows were found for the selected experiment.")
    return (vector_aggregated,)


@app.cell
def _(
    llm_experiment_id,
    llm_meta,
    snapshot_frame,
    table_columns,
    table_exists,
):
    llm_point_columns = table_columns(llm_meta["snapshot_path"], "llm_points")
    label_select = "p.label AS label" if "label" in llm_point_columns else "'' AS label"
    expected_phase_select = (
        "p.expected_phase AS expected_phase"
        if "expected_phase" in llm_point_columns
        else "'' AS expected_phase"
    )

    llm_primary = snapshot_frame(
        llm_meta["snapshot_path"],
        f"""
        SELECT
            p.experiment_id,
            p.config,
            p.num_issues,
            p.d_value,
            p.fd_value,
            {label_select},
            {expected_phase_select},
            COUNT(*) AS completed_runs,
            AVG(m.r_w_mu) AS r_w_mu,
            AVG(m.r_mu_c) AS r_mu_c,
            AVG(m.r_c_w) AS r_c_w
        FROM llm_points p
        JOIN llm_runs r ON r.point_id = p.id
        JOIN llm_run_metrics m ON m.run_id = r.id
        WHERE p.experiment_id = ?
          AND r.status = 'completed'
          AND m.metric_status = 'completed'
        GROUP BY p.id
        ORDER BY p.config, p.num_issues, p.d_value, p.fd_value
        """,
        (llm_experiment_id.value,),
    )

    if table_exists(llm_meta["snapshot_path"], "llm_text_projection_metrics"):
        llm_secondary = snapshot_frame(
            llm_meta["snapshot_path"],
            f"""
            SELECT
                p.experiment_id,
                p.config,
                p.num_issues,
                p.d_value,
                p.fd_value,
                {label_select},
                {expected_phase_select},
                COUNT(*) AS completed_runs,
                AVG(pm.r_w_mu) AS r_w_mu,
                AVG(pm.r_mu_c) AS r_mu_c,
                AVG(pm.r_c_w) AS r_c_w
            FROM llm_points p
            JOIN llm_runs r ON r.point_id = p.id
            JOIN llm_text_projection_metrics pm ON pm.run_id = r.id
            WHERE p.experiment_id = ?
              AND r.status = 'completed'
              AND pm.projection_role = 'secondary'
            GROUP BY p.id
            ORDER BY p.config, p.num_issues, p.d_value, p.fd_value
            """,
            (llm_experiment_id.value,),
        )
    else:
        llm_secondary = llm_primary.iloc[0:0].copy()
    return llm_primary, llm_secondary


@app.cell
def _(llm_primary, llm_secondary, mo, vector_aggregated):
    vector_configs = sorted(int(value) for value in vector_aggregated["config"].unique())
    vector_issue_counts = sorted(int(value) for value in vector_aggregated["num_issues"].unique())
    llm_configs = sorted(int(value) for value in llm_primary["config"].unique())
    llm_issue_counts = sorted(int(value) for value in llm_primary["num_issues"].unique())

    vector_config = mo.ui.dropdown(options=vector_configs, value=vector_configs[0], label="Vector config")
    vector_num_issues = mo.ui.dropdown(
        options=vector_issue_counts,
        value=vector_issue_counts[0],
        label="Vector num_issues",
    )
    llm_config = mo.ui.dropdown(options=llm_configs, value=llm_configs[0], label="LLM config")
    llm_num_issues = mo.ui.dropdown(
        options=llm_issue_counts,
        value=llm_issue_counts[0],
        label="LLM num_issues",
    )
    metric = mo.ui.dropdown(
        options={label: key for key, label in {
            "r_w_mu": "r_w_mu mean",
            "r_mu_c": "r_mu_c mean",
            "r_c_w": "r_c_w mean",
            "balance_affective": "affective balance mean",
            "balance_ideological": "ideological balance mean",
            "r_w_mu_std": "r_w_mu std",
            "r_mu_c_std": "r_mu_c std",
            "r_c_w_std": "r_c_w std",
            "balance_affective_std": "affective balance std",
            "balance_ideological_std": "ideological balance std",
        }.items()},
        value="r_w_mu mean",
        label="Selected metric",
    )
    show_labels = mo.ui.checkbox(value=True, label="Annotate LLM labels")
    show_secondary = mo.ui.checkbox(value=not llm_secondary.empty, label="Overlay secondary projection if available")

    mo.md("## Slice Controls")
    vector_config
    vector_num_issues
    llm_config
    llm_num_issues
    metric
    show_labels
    show_secondary
    return (
        llm_config,
        llm_num_issues,
        metric,
        show_labels,
        show_secondary,
        vector_config,
        vector_num_issues,
    )


@app.cell
def _(
    llm_config,
    llm_num_issues,
    llm_primary,
    llm_secondary,
    vector_aggregated,
    vector_config,
    vector_num_issues,
):
    vector_filtered = vector_aggregated[
        (vector_aggregated["config"] == vector_config.value)
        & (vector_aggregated["num_issues"] == vector_num_issues.value)
    ].copy()
    llm_filtered = llm_primary[
        (llm_primary["config"] == llm_config.value)
        & (llm_primary["num_issues"] == llm_num_issues.value)
    ].copy()
    llm_secondary_filtered = llm_secondary[
        (llm_secondary["config"] == llm_config.value)
        & (llm_secondary["num_issues"] == llm_num_issues.value)
    ].copy()

    if vector_filtered.empty:
        raise ValueError("The selected vector slice has no rows.")
    if llm_filtered.empty:
        raise ValueError("The selected LLM slice has no completed metric rows.")
    return llm_filtered, llm_secondary_filtered, vector_filtered


@app.cell
def _(DIVERGING_METRICS, METRIC_LABELS, VECTOR_METRIC_COLUMNS, np, pd, plt):
    def grid_for(frame: pd.DataFrame, metric_column: str):
        d_values = np.sort(frame["d_value"].unique())
        fd_values = np.sort(frame["fd_value"].unique())
        matrix = np.full((len(fd_values), len(d_values)), np.nan)
        d_lookup = {float(value): index for index, value in enumerate(d_values)}
        fd_lookup = {float(value): index for index, value in enumerate(fd_values)}

        for row in frame.itertuples():
            matrix[fd_lookup[float(row.fd_value)], d_lookup[float(row.d_value)]] = float(
                getattr(row, metric_column)
            )
        return d_values, fd_values, matrix

    def finite_values(matrix: np.ndarray) -> np.ndarray:
        values = matrix[np.isfinite(matrix)]
        return values if values.size else np.array([], dtype=float)

    def color_settings(metric_key: str, values: np.ndarray):
        if values.size == 0:
            return ("viridis", (0.0, 1.0))
        if metric_key.endswith("_std"):
            upper = max(float(values.max()), np.finfo(float).eps)
            return ("viridis", (0.0, upper))
        if metric_key in DIVERGING_METRICS:
            bound = max(abs(float(values.min())), abs(float(values.max())), np.finfo(float).eps)
            return ("coolwarm", (-bound, bound))
        lower = float(values.min())
        upper = float(values.max())
        if lower == upper:
            lower -= 1e-6
            upper += 1e-6
        return ("magma", (lower, upper))

    def overlay_axis(
        ax,
        vector_frame: pd.DataFrame,
        metric_key: str,
        llm_frame: pd.DataFrame,
        *,
        llm_secondary_frame: pd.DataFrame | None = None,
        annotate: bool = True,
        include_secondary: bool = True,
    ):
        vector_metric = VECTOR_METRIC_COLUMNS[metric_key]
        d_values, fd_values, matrix = grid_for(vector_frame, vector_metric)
        cmap, colorrange = color_settings(metric_key, finite_values(matrix))

        image = ax.imshow(
            matrix,
            origin="lower",
            aspect="auto",
            extent=[float(d_values.min()), float(d_values.max()), float(fd_values.min()), float(fd_values.max())],
            cmap=cmap,
            vmin=colorrange[0],
            vmax=colorrange[1],
        )
        primary = ax.scatter(
            llm_frame["d_value"],
            llm_frame["fd_value"],
            c=llm_frame[metric_key],
            cmap=cmap,
            vmin=colorrange[0],
            vmax=colorrange[1],
            s=80,
            edgecolors="black",
            linewidths=0.9,
            zorder=3,
            label="LLM primary",
        )
        if include_secondary and llm_secondary_frame is not None and not llm_secondary_frame.empty:
            ax.scatter(
                llm_secondary_frame["d_value"],
                llm_secondary_frame["fd_value"],
                c=llm_secondary_frame[metric_key],
                cmap=cmap,
                vmin=colorrange[0],
                vmax=colorrange[1],
                s=95,
                marker="X",
                edgecolors="white",
                linewidths=0.9,
                zorder=4,
                label="LLM secondary",
            )
        if annotate:
            for row in llm_frame.itertuples():
                label = getattr(row, "label", "") or getattr(row, "expected_phase", "")
                if label:
                    ax.annotate(
                        label,
                        (float(row.d_value), float(row.fd_value)),
                        xytext=(5, 4),
                        textcoords="offset points",
                        fontsize=8,
                        color="black",
                        zorder=5,
                    )
        ax.set_xlabel("intensity_discrimination")
        ax.set_ylabel("f_d")
        ax.set_title(METRIC_LABELS[metric_key])
        ax.legend(loc="upper left")
        return image, primary

    def vector_overview_figure(vector_frame: pd.DataFrame, metric_keys: list[str], *, title: str):
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
        fig.suptitle(title, fontsize=16)
        axes_flat = axes.flatten()
        for index, metric_key in enumerate(metric_keys):
            ax = axes_flat[index]
            vector_metric = VECTOR_METRIC_COLUMNS[metric_key]
            d_values, fd_values, matrix = grid_for(vector_frame, vector_metric)
            cmap, colorrange = color_settings(metric_key, finite_values(matrix))
            image = ax.imshow(
                matrix,
                origin="lower",
                aspect="auto",
                extent=[float(d_values.min()), float(d_values.max()), float(fd_values.min()), float(fd_values.max())],
                cmap=cmap,
                vmin=colorrange[0],
                vmax=colorrange[1],
            )
            ax.set_title(METRIC_LABELS[metric_key])
            ax.set_xlabel("intensity_discrimination")
            ax.set_ylabel("f_d")
            fig.colorbar(image, ax=ax, shrink=0.85)
        axes_flat[-1].axis("off")
        return fig

    def overlay_triptych(
        vector_frame: pd.DataFrame,
        llm_frame: pd.DataFrame,
        *,
        llm_secondary_frame: pd.DataFrame | None = None,
        annotate: bool = True,
        include_secondary: bool = True,
        title: str,
    ):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
        fig.suptitle(title, fontsize=16)
        for ax, metric_key in zip(axes, ["r_w_mu", "r_mu_c", "r_c_w"], strict=True):
            image, _ = overlay_axis(
                ax,
                vector_frame,
                metric_key,
                llm_frame,
                llm_secondary_frame=llm_secondary_frame,
                annotate=annotate,
                include_secondary=include_secondary,
            )
            fig.colorbar(image, ax=ax, shrink=0.82)
        return fig

    def single_overlay_figure(
        vector_frame: pd.DataFrame,
        llm_frame: pd.DataFrame,
        metric_key: str,
        *,
        llm_secondary_frame: pd.DataFrame | None = None,
        annotate: bool = True,
        include_secondary: bool = True,
        title: str,
    ):
        fig, ax = plt.subplots(figsize=(8.5, 6.5), constrained_layout=True)
        image, _ = overlay_axis(
            ax,
            vector_frame,
            metric_key,
            llm_frame,
            llm_secondary_frame=llm_secondary_frame,
            annotate=annotate,
            include_secondary=include_secondary,
        )
        fig.suptitle(title, fontsize=16)
        fig.colorbar(image, ax=ax, shrink=0.9)
        return fig
    return overlay_triptych, single_overlay_figure, vector_overview_figure


@app.cell
def _(llm_filtered, llm_secondary_filtered, mo, vector_filtered):
    mo.md(
        "\n".join(
            [
                "## Slice Summary",
                f"- Vector points: `{len(vector_filtered)}`",
                f"- LLM points with completed primary metrics: `{len(llm_filtered)}`",
                f"- LLM points with completed secondary metrics: `{len(llm_secondary_filtered)}`",
            ]
        )
    )
    return


@app.cell
def _(vector_filtered):
    vector_filtered.head()
    return


@app.cell
def _(llm_filtered):
    llm_filtered
    return


@app.cell
def _(llm_secondary_filtered):
    llm_secondary_filtered
    return


@app.cell
def _(vector_filtered, vector_overview_figure):
    mean_figure = vector_overview_figure(
        vector_filtered,
        ["r_w_mu", "r_mu_c", "r_c_w", "balance_affective", "balance_ideological"],
        title="Theoretical mean phase diagrams",
    )
    mean_figure
    return


@app.cell
def _(vector_filtered, vector_overview_figure):
    std_figure = vector_overview_figure(
        vector_filtered,
        ["r_w_mu_std", "r_mu_c_std", "r_c_w_std", "balance_affective_std", "balance_ideological_std"],
        title="Theoretical uncertainty maps",
    )
    std_figure
    return


@app.cell
def _(
    llm_filtered,
    llm_secondary_filtered,
    overlay_triptych,
    show_labels,
    show_secondary,
    vector_filtered,
):
    comparison_figure = overlay_triptych(
        vector_filtered,
        llm_filtered,
        llm_secondary_frame=llm_secondary_filtered,
        annotate=show_labels.value,
        include_secondary=show_secondary.value,
        title="LLM metrics overlaid on theoretical phase diagrams",
    )
    comparison_figure
    return


@app.cell
def _(
    llm_filtered,
    llm_secondary_filtered,
    metric,
    show_labels,
    show_secondary,
    single_overlay_figure,
    vector_filtered,
):
    selected_overlay = single_overlay_figure(
        vector_filtered,
        llm_filtered,
        metric.value,
        llm_secondary_frame=llm_secondary_filtered,
        annotate=show_labels.value,
        include_secondary=show_secondary.value,
        title=f"Selected overlay: {metric.value}",
    )
    selected_overlay
    return


if __name__ == "__main__":
    app.run()
