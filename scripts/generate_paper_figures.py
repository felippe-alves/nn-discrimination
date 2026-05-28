"""
generate_paper_figures.py
Produces 4 publication-quality figures for the LLM discrimination model paper.
Output: output/fig_*.pdf and output/fig_*.png
"""

import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Palatino", "serif"],
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.usetex": False,
})

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "output",
)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_fig(fig, name):
    for ext in ("pdf", "png"):
        path = os.path.join(OUTPUT_DIR, f"{name}.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"  saved: {path}")


# ===========================================================================
# Figure 1 — LLM Simulation Architecture (pipeline)
# ===========================================================================
def make_fig_pipeline():
    fig, ax = plt.subplots(figsize=(7, 2.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    BOX_COLOR = "#d0e8ff"
    TEXT_COLOR = "#2060a0"
    EDGE_COLOR = "#2060a0"
    ARROW_COLOR = "#2060a0"

    boxes = [
        {
            "x": 0.02, "y": 0.15, "w": 0.20, "h": 0.70,
            "title": "Agent\nInitialization",
            "bullets": [
                "persona card",
                "community (A/B)",
                "ideology stances\n(12 issues)",
                "trust map (N×N)",
            ],
        },
        {
            "x": 0.27, "y": 0.15, "w": 0.20, "h": 0.70,
            "title": "Interaction\nStep ×T",
            "bullets": [
                "random emitter →\nutterance template",
                "receptor → JSON\nupdate (stance,\ntrust, reaction)",
            ],
        },
        {
            "x": 0.52, "y": 0.15, "w": 0.20, "h": 0.70,
            "title": "Post-Run\nQuestionnaire",
            "bullets": [
                "60-item\nideology Q",
                "N×N trust Q",
            ],
        },
        {
            "x": 0.77, "y": 0.15, "w": 0.20, "h": 0.70,
            "title": "Order\nParameters",
            "bullets": [
                "r_wμ",
                "r_μc",
                "r_cw",
                "gap amplification",
            ],
        },
    ]

    for b in boxes:
        fancy = FancyBboxPatch(
            (b["x"], b["y"]), b["w"], b["h"],
            boxstyle="round,pad=0.02",
            facecolor=BOX_COLOR,
            edgecolor=EDGE_COLOR,
            linewidth=1.2,
            transform=ax.transAxes,
        )
        ax.add_patch(fancy)

        title_y = b["y"] + b["h"] - 0.08
        ax.text(
            b["x"] + b["w"] / 2, title_y,
            b["title"],
            transform=ax.transAxes,
            ha="center", va="top",
            fontsize=8.5, fontweight="bold",
            color=TEXT_COLOR,
        )

        # Horizontal separator
        sep_y = title_y - 0.115
        ax.plot(
            [b["x"] + 0.01, b["x"] + b["w"] - 0.01],
            [sep_y, sep_y],
            transform=ax.transAxes,
            color=EDGE_COLOR, linewidth=0.7, linestyle="-",
        )

        bullet_top = sep_y - 0.04
        step = (bullet_top - (b["y"] + 0.04)) / max(len(b["bullets"]), 1)
        for i, btext in enumerate(b["bullets"]):
            ax.text(
                b["x"] + 0.015, bullet_top - i * step - step / 2,
                f"• {btext}",
                transform=ax.transAxes,
                ha="left", va="center",
                fontsize=7, color=TEXT_COLOR,
                linespacing=1.2,
            )

    # Arrows between boxes
    for i in range(len(boxes) - 1):
        x_start = boxes[i]["x"] + boxes[i]["w"] + 0.005
        x_end = boxes[i + 1]["x"] - 0.005
        y_mid = 0.50

        arrow = FancyArrowPatch(
            (x_start, y_mid), (x_end, y_mid),
            transform=ax.transAxes,
            arrowstyle="->",
            mutation_scale=14,
            color=ARROW_COLOR,
            linewidth=1.2,
        )
        ax.add_patch(arrow)

    fig.tight_layout(pad=0.3)
    return fig


# ===========================================================================
# Figure 2 — qwen2.5:14b Gap Amplification (bar chart)
# ===========================================================================
def make_fig_qwen_probe():
    groups = ["d=0.0\nf_d=0.5", "d=0.5\nf_d=0.5", "d=1.0\nf_d=0.5", "d=0.5\nf_d=0.25"]
    rep1 = [0.621, 0.993, 1.006, 1.051]
    rep2 = [0.931, 0.965, 0.994, 0.983]

    x = np.arange(len(groups))
    width = 0.35

    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    bars1 = ax.bar(x - width / 2, rep1, width, label="Rep 1", color="steelblue", edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x + width / 2, rep2, width, label="Rep 2", color="cornflowerblue", edgecolor="white", linewidth=0.5)

    # Phase boundary line
    ax.axhline(1.0, color="red", linestyle="--", linewidth=1.0, label="phase boundary", zorder=3)
    ax.text(3.75, 1.005, "phase\nboundary", color="red", fontsize=6.5, va="bottom", ha="right")

    # Mean labels above each group
    for i, (r1, r2) in enumerate(zip(rep1, rep2)):
        mean = (r1 + r2) / 2
        ax.text(x[i], max(r1, r2) + 0.025, f"μ={mean:.3f}", ha="center", va="bottom", fontsize=6.5, color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=7.5)
    ax.set_ylabel("Gap amplification")
    ax.set_title("qwen2.5:14b — Gap Amplification by Sweep Point")
    ax.set_ylim(0, 1.22)
    ax.legend(loc="upper left", framealpha=0.8, fontsize=7)
    fig.tight_layout()
    return fig


# ===========================================================================
# Figure 3 — Multi-Model Comparison (actual measured r_mu_c values)
# ===========================================================================
def make_fig_model_comparison():
    groups = ["d=0.0\nf=0.5", "d=0.5\nf=0.5", "d=1.0\nf=0.5", "d=0.5\nf=0.25"]

    # Actual measured r_mu_c means and half-ranges (n=2 reps each)
    qwen_means = np.array([0.146, 0.150, 0.127, 0.132])
    gpt_means  = np.array([0.138, 0.129, 0.160, 0.135])
    mist_means = np.array([0.333, 0.304, 0.281, 0.308])
    llam_means = np.array([0.093, 0.095, 0.118, 0.104])
    qwen_err   = np.array([0.035, 0.003, 0.024, 0.001])
    gpt_err    = np.array([0.035, 0.007, 0.004, 0.015])
    mist_err   = np.array([0.014, 0.013, 0.008, 0.000])
    llam_err   = np.array([0.015, 0.028, 0.015, 0.026])

    x = np.arange(len(groups))
    width = 0.20

    fig, ax = plt.subplots(figsize=(7.5, 3.5))

    ax.bar(x - 1.5*width, llam_means, width, yerr=llam_err, capsize=3,
           label="Llama 3.1 8B", color="#984ea3", edgecolor="white", linewidth=0.5,
           error_kw={"elinewidth": 1.0, "ecolor": "#6a3d9a"})
    ax.bar(x - 0.5*width, qwen_means, width, yerr=qwen_err, capsize=3,
           label="qwen2.5:14b", color="#2171b5", edgecolor="white", linewidth=0.5,
           error_kw={"elinewidth": 1.0, "ecolor": "#1a4c80"})
    ax.bar(x + 0.5*width, gpt_means, width, yerr=gpt_err, capsize=3,
           label="gpt-4.1-mini", color="#ef6548", edgecolor="white", linewidth=0.5,
           error_kw={"elinewidth": 1.0, "ecolor": "#c0392b"})
    ax.bar(x + 1.5*width, mist_means, width, yerr=mist_err, capsize=3,
           label="Mistral Nemo", color="#41ab5d", edgecolor="white", linewidth=0.5,
           error_kw={"elinewidth": 1.0, "ecolor": "#238b45"})

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8)
    ax.set_ylabel("r_mu_c (ideology group separation)")
    ax.set_title("Cross-Model Comparison: Ideology Group Separation at 4 Sweep Points")
    ax.set_ylim(0, 0.43)
    ax.legend(loc="upper right", framealpha=0.8, fontsize=7.5, ncol=2)

    # Annotation: Mistral outlier at p3
    p3_idx = 2
    ax.annotate(
        "Mistral Nemo: ~2× higher\n(lighter RLHF)",
        xy=(p3_idx + 1.5*width, mist_means[p3_idx] + mist_err[p3_idx] + 0.01),
        xytext=(p3_idx + 0.35, mist_means[p3_idx] + 0.07),
        fontsize=7, color="#238b45",
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2",
                        color="#238b45", lw=0.9),
        ha="center",
    )

    fig.tight_layout()
    return fig


# ===========================================================================
# Figure 4 — RLHF Intensity Hypothesis (horizontal bar chart)
# ===========================================================================
def make_fig_rlhf_gradient():
    # Sorted by measured r_mu_c at d=1.0, f_d=0.5 (ascending = bottom to top)
    models = [
        "Dolphin\n(de-aligned)",
        "Mistral Nemo",
        "qwen2.5:14b",
        "gpt-4.1-mini",
        "gpt-4.1-nano",
        "Llama 3.1 8B",
    ]
    values = [0.40, 0.281, 0.127, 0.160, 0.164, 0.118]
    measured = [False, True, True, True, True, True]

    # Gradient: red (heavy RLHF, low separation) → green (light RLHF, high separation)
    cmap = LinearSegmentedColormap.from_list("rlhf", ["#d73027", "#f7f7f7", "#1a9641"])
    norm_vals = np.array(values)
    norm_vals_scaled = (norm_vals - norm_vals.min()) / (norm_vals.max() - norm_vals.min())
    colors = [cmap(v) for v in norm_vals_scaled]

    y = np.arange(len(models))

    fig, ax = plt.subplots(figsize=(4.5, 3.2))

    for i, (val, is_measured, color, model) in enumerate(zip(values, measured, colors, models)):
        hatch = None if is_measured else "///"
        ax.barh(
            y[i], val,
            color=color,
            edgecolor="#333333",
            linewidth=0.7,
            hatch=hatch,
            height=0.6,
        )
        label = f"{val:.3f}" if is_measured else "pending"
        ax.text(val + 0.005, y[i], label, va="center", fontsize=7, color="#333333")

    ax.set_yticks(y)
    ax.set_yticklabels(models, fontsize=8)
    ax.set_xlabel("r_mu_c at d=1.0 (ideology group separation)")
    ax.set_title("RLHF Intensity Hypothesis")
    ax.set_xlim(0, 0.52)

    # Legend patches
    patch_measured = mpatches.Patch(facecolor="lightgray", edgecolor="#333333", linewidth=0.7, label="measured")
    patch_expected = mpatches.Patch(facecolor="lightgray", edgecolor="#333333", linewidth=0.7, hatch="///", label="expected / pending")
    ax.legend(handles=[patch_measured, patch_expected], loc="lower right", fontsize=7, framealpha=0.8)

    ax.annotate(
        "← heavier RLHF",
        xy=(0.01, 0.5), xycoords="axes fraction",
        xytext=(0.01, 0.05),
        fontsize=7, color="#888888",
        arrowprops=dict(arrowstyle="-|>", color="#888888", lw=0.8),
    )

    fig.tight_layout()
    return fig


# ===========================================================================
# Main
# ===========================================================================
def main():
    print("Generating paper figures …")

    print("\nFigure 1: fig_pipeline")
    fig1 = make_fig_pipeline()
    save_fig(fig1, "fig_pipeline")
    plt.close(fig1)

    print("\nFigure 2: fig_qwen_probe")
    fig2 = make_fig_qwen_probe()
    save_fig(fig2, "fig_qwen_probe")
    plt.close(fig2)

    print("\nFigure 3: fig_model_comparison")
    fig3 = make_fig_model_comparison()
    save_fig(fig3, "fig_model_comparison")
    plt.close(fig3)

    print("\nFigure 4: fig_rlhf_gradient")
    fig4 = make_fig_rlhf_gradient()
    save_fig(fig4, "fig_rlhf_gradient")
    plt.close(fig4)

    print("\nDone.")


if __name__ == "__main__":
    main()
