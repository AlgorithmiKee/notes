#!/usr/bin/env python3
"""Generate lda_plot.svg, qda_plot.svg, and gnb_plot.svg beside this script.

Usage: python lda_qda.py
Requires: numpy, matplotlib, scipy, scikit-learn
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
from scipy.stats import multivariate_normal
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.naive_bayes import GaussianNB

if __package__:
    from .plot_style import (
        BLUE, FRAME, INK, ORANGE, font_rc_params, print_font_family,
        select_font_family,
    )
else:
    from plot_style import (
        BLUE, FRAME, INK, ORANGE, font_rc_params, print_font_family,
        select_font_family,
    )

OUTPUT_DIR = Path(__file__).resolve().parent


def decision_scores(model, grid):
    """Return binary log-odds scores in positive-class direction."""
    if hasattr(model, 'decision_function'):
        return model.decision_function(grid)

    log_probabilities = model.predict_log_proba(grid)
    return log_probabilities[:, 1] - log_probabilities[:, 0]


def plot_discriminant_analysis(name, model, means, covariances, n_per_class):
    """Overlay a fitted decision boundary on the true class densities."""
    # Keep the original notebook's sample sequence for each experiment.
    rng = np.random.RandomState(0)
    samples = [rng.multivariate_normal(mean, cov, n_per_class)
               for mean, cov in zip(means, covariances)]
    x = np.vstack(samples)
    y = np.repeat([0, 1], n_per_class)
    model.fit(x, y)

    xx, yy = np.meshgrid(*(np.linspace(lo - 1, hi + 1, 200)
                           for lo, hi in zip(x.min(axis=0), x.max(axis=0))))
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    scores = decision_scores(model, grid).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 5.8))
    ax.contourf(xx, yy, scores, levels=[-np.inf, 0, np.inf],
                colors=[BLUE, ORANGE], alpha=0.055)
    for i, (color, marker) in enumerate(((BLUE, 'o'), (ORANGE, '^'))):
        density = multivariate_normal.pdf(grid, means[i], covariances[i])
        ax.contourf(xx, yy, density.reshape(xx.shape),
                    levels=density.max() * np.array([0.05, 0.2, 0.4, 0.65, 1]),
                    colors=[to_rgba(color, a) for a in (0.08, 0.16, 0.24, 0.34)])
        ax.scatter(*samples[i].T, marker=marker, s=30, color=color,
                   edgecolors='white', linewidths=0.6, label=f'Class {i + 1}',
                   zorder=3)

    boundary = ax.contour(xx, yy, scores, levels=[0], colors=[INK], linewidths=2.3)
    handles, _ = ax.get_legend_handles_labels()
    line = boundary.legend_elements()[0][0]
    line.set_label('Fitted boundary')
    ax.legend(handles=[*handles, line], loc='upper center',
              bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=12)
    ax.set_title(f'{name} decision boundary', fontsize=17, weight='bold', pad=24)
    ax.text(0.5, 1.02, 'Contours show the true class densities',
            transform=ax.transAxes, ha='center', fontsize=11)
    ax.set_xlabel('Feature 1', fontsize=13)
    ax.set_ylabel('Feature 2', fontsize=13)
    ax.set_aspect('equal')
    ax.grid(color=FRAME, alpha=0.2, linewidth=0.7)
    fig.savefig(OUTPUT_DIR / f'{name.lower()}_plot.svg', bbox_inches='tight',
                metadata={'Date': None})
    plt.close(fig)


def main():
    shared = [[1, 0.5], [0.5, 1]]
    font_family = select_font_family()
    with plt.rc_context({**font_rc_params(font_family),
                         'svg.hashsalt': 'lda_qda',
                         'text.color': INK, 'axes.labelcolor': INK,
                         'axes.edgecolor': FRAME, 'xtick.color': INK,
                         'ytick.color': INK}):
        plot_discriminant_analysis(
            'LDA', LinearDiscriminantAnalysis(), means=[[1, 1], [3, 1]],
            covariances=[shared, shared], n_per_class=100)
        plot_discriminant_analysis(
            'QDA', QuadraticDiscriminantAnalysis(), means=[[1, 1], [3, 0]],
            covariances=[shared, [[0.8, -0.2], [-0.2, 0.5]]], n_per_class=100)
        plot_discriminant_analysis(
            'GNB', GaussianNB(), means=[[1, 1], [3, 0]],
            covariances=[[[1, 0], [0, 0.5]], [[0.5, 0], [0, 1.2]]],
            n_per_class=100)
    print_font_family(font_family)


if __name__ == '__main__':
    main()
