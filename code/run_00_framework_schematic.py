"""Figure 1: schematic of the SAGE-Net framework (data layers, two modules, explanation engine, outputs)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import plotting as P
import utils_io as U

log = U.get_logger("step00")


def box(ax, x, y, w, h, text, fc, ec="#2B2F36", fs=7.4, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#3A3F47", shrinkA=1, shrinkB=1))


def main() -> None:
    P.setup_style()
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.105, 0.965, "Data layers", ha="center", fontsize=8.5, fontweight="bold")
    ax.text(0.47, 0.965, "Modules", ha="center", fontsize=8.5, fontweight="bold")
    ax.text(0.85, 0.965, "SAGE-X explanation engine", ha="center", fontsize=8.5, fontweight="bold")
    box(ax, 0.005, 0.70, 0.205, 0.20, "EEOC closure matrix\n85 bases x 21 actions\nFY2010 to FY2017", "#E8EEF6", fs=6.9)
    box(ax, 0.005, 0.40, 0.205, 0.20, "EEOC charge receipts\n51 states, 9 outcomes\nFY2010 to FY2022", "#E8EEF6", fs=6.9)
    box(ax, 0.005, 0.10, 0.205, 0.20, "Open covariates\nCensus, BLS, BDS\nstate boundaries", "#E8EEF6", fs=6.9)
    box(ax, 0.30, 0.62, 0.34, 0.31, "SAGE-R (redress)\nbasis and group embeddings\nneural pathway logits\nDirichlet-multinomial likelihood", "#F6E9E3", fs=6.9)
    box(ax, 0.30, 0.14, 0.34, 0.42, "SAGE-F (filing)\nfive group encoders\nadditive state effect\nlinear skip and deep trunk\nnegative-binomial heads\ndeep ensemble", "#E4F1EE", fs=6.9)
    box(ax, 0.71, 0.62, 0.27, 0.31, "Aitchison decomposition\nof pathway gaps\nrelief counterfactuals", "#F2ECF8", fs=6.9)
    box(ax, 0.71, 0.14, 0.27, 0.42, "Exact group Shapley values\nensemble uncertainty\nstability and faithfulness\namplification audit", "#F2ECF8", fs=6.9)
    arrow(ax, (0.215, 0.80), (0.30, 0.78))
    arrow(ax, (0.215, 0.50), (0.30, 0.40))
    arrow(ax, (0.215, 0.20), (0.30, 0.27))
    arrow(ax, (0.645, 0.78), (0.71, 0.78))
    arrow(ax, (0.645, 0.35), (0.71, 0.35))
    box(ax, 0.30, 0.015, 0.68, 0.075, "Outputs: maps, driver attributions, hotspots, pathway gaps, relief shortfall, benchmarks", "#FFF6DD", fs=6.6)
    P.save_fig(fig, "Fig01_framework_schematic")
    log.info("figure 1 written")


if __name__ == "__main__":
    main()
