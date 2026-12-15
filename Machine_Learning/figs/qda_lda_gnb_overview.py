#!/usr/bin/env python3
"""Draw a 2x2 comparison of Gaussian classifiers as an editable SVG.

Usage: python gaussian_decision_boundaries.py [output.svg]
Requires: numpy, matplotlib
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba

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

COLORS = (BLUE, ORANGE)
MEANS = np.array([[-1.25, -0.27], [1.25, 0.27]])
PRIORS = np.array([0.5, 0.5])
# Base QDA model: distinct, positive-definite covariance matrices.
S1 = np.array([[1.05, 0.43], [0.43, 0.65]])
S2 = np.array([[0.66, 0.40], [0.40, 1.30]])
# Equal class weights are used to pool the class covariances.
SHARED = (S1 + S2) / 2

def diagonal(s):
    return np.diag(np.diag(s))

MODELS = {
    'LDA': (SHARED, SHARED),
    'LDA + GNB': (diagonal(SHARED), diagonal(SHARED)),
    'QDA': (S1, S2),
    'GNB': (diagonal(S1), diagonal(S2)),
}
XLIM, YLIM = (-3.9, 3.9), (-2.70, 2.70)
ELLIPSE_RADIUS = 1.43  # Mahalanobis radius, identical in all panels


def log_discriminant(points, mean, covariance, prior):
    """Gaussian log joint density, up to a class-independent constant."""
    sign, logdet = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise ValueError('Covariance must be positive definite.')
    delta = points - mean
    # Cholesky whitening avoids explicitly forming a matrix inverse.
    chol = np.linalg.cholesky(covariance)
    whitened = np.linalg.solve(chol, delta.reshape(-1, 2).T)
    mahal2 = np.sum(whitened**2, axis=0).reshape(delta.shape[:-1])
    return np.log(prior) - 0.5 * (logdet + mahal2)


def draw_ellipse(ax, mean, covariance, color):
    # Eigenvectors give principal-axis directions; eigenvalues give variances.
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    width, height = 2 * ELLIPSE_RADIUS * np.sqrt(eigenvalues)
    ax.add_patch(Ellipse(mean, width, height, angle=angle,
                         facecolor=to_rgba(color, 0.12), edgecolor=color,
                         linewidth=3.0, zorder=2))
    ax.scatter(*mean, s=90, c=[color], edgecolors='none', zorder=4)


def draw_boundary(ax, covariances):
    """Plot the Bayes-optimal boundary for the specified Gaussian model."""
    c1, c2 = covariances
    if np.allclose(c1, c2, atol=1e-12, rtol=0):
        # Shared covariance: g2 - g1 = w^T x + b, exactly linear.
        w = np.linalg.solve(c1, MEANS[1] - MEANS[0])
        b = (-0.5 * (MEANS[1] + MEANS[0]) @ w
             + np.log(PRIORS[1] / PRIORS[0]))
        if np.linalg.norm(w) == 0:
            return  # no unique line for identical class means
        if abs(w[0]) >= abs(w[1]):
            y = np.array(YLIM)
            x = -(w[1] * y + b) / w[0]
        else:
            x = np.array(XLIM)
            y = -(w[0] * x + b) / w[1]
        ax.plot(x, y, color=INK, linewidth=3.2, zorder=5)
    else:
        # Distinct covariances: g2 - g1 = 0 is a quadratic conic.
        # Extract every visible branch of its zero-level set numerically.
        x = np.linspace(*XLIM, 801)
        y = np.linspace(*YLIM, 601)
        xx, yy = np.meshgrid(x, y)
        points = np.stack((xx, yy), axis=-1)
        g1 = log_discriminant(points, MEANS[0], c1, PRIORS[0])
        g2 = log_discriminant(points, MEANS[1], c2, PRIORS[1])
        ax.contour(xx, yy, g2 - g1, levels=[0], colors=[INK],
                   linewidths=3.2, zorder=5)


def draw_panel(fig, x, y, name, covariances):
    # Positions are figure fractions, with a separate footer for each title.
    width, plot_height, footer = 0.315, 0.290, 0.074
    ax = fig.add_axes([x, y + footer, width, plot_height])
    ax.set(xlim=XLIM, ylim=YLIM, aspect='equal')
    ax.set_axis_off()
    for mean, cov, color in zip(MEANS, covariances, COLORS):
        draw_ellipse(ax, mean, cov, color)
    draw_boundary(ax, covariances)

    # Transparent border on top of the plotting axes.
    fig.add_artist(FancyBboxPatch(
        (x, y), width, plot_height + footer,
        boxstyle='round,pad=0,rounding_size=0.012',
        transform=fig.transFigure, facecolor='none', edgecolor=FRAME,
        linewidth=1.8, zorder=10))
    fig.add_artist(Line2D([x, x + width], [y + footer] * 2,
                          transform=fig.transFigure, color=FRAME,
                          linewidth=1.5, zorder=10))
    fig.text(x + width / 2, y + footer / 2, name, ha='center', va='center',
             fontsize=25, fontweight='bold', color=INK)


def arrow(fig, start, end):
    fig.add_artist(FancyArrowPatch(start, end, transform=fig.transFigure,
                                  arrowstyle='->', mutation_scale=28,
                                  shrinkA=0, shrinkB=0, color=INK,
                                  linewidth=2.3))


def make_figure(output):
    fig = plt.figure(figsize=(14, 10.5), facecolor='white')
    left, right = 0.032, 0.653
    bottom, top = 0.090, 0.596
    draw_panel(fig, left, top, 'LDA', MODELS['LDA'])
    draw_panel(fig, right, top, 'LDA + GNB', MODELS['LDA + GNB'])
    draw_panel(fig, left, bottom, 'QDA', MODELS['QDA'])
    draw_panel(fig, right, bottom, 'GNB', MODELS['GNB'])

    for y in (top, bottom):
        ay = y + 0.179
        arrow(fig, (0.377, ay), (0.624, ay))
        fig.text(0.5005, ay + 0.023, 'Diagonal\ncovariance',
                 ha='center', va='bottom', fontsize=21, color=INK)
    for x in (left, right):
        cx = x + 0.315 / 2
        arrow(fig, (cx, 0.475), (cx, 0.578))
        fig.text(cx + 0.023, 0.526, 'Shared\ncovariance',
                 ha='left', va='center', fontsize=21, color=INK)

    handles = [Line2D([], [], marker='o', linestyle='none', markersize=13,
                      markerfacecolor=c, markeredgecolor='none', label=label)
               for c, label in zip(COLORS, ('Class 1', 'Class 2'))]
    handles.append(Line2D([], [], color=INK, linewidth=3.2,
                          label='Decision boundary'))
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.026, 0.017),
               ncol=3, frameon=False, fontsize=20, handlelength=1.6,
               handletextpad=0.5, columnspacing=3.3, borderaxespad=0,
               labelcolor=INK)
    fig.savefig(output, format='svg', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', type=Path,
                        default=Path(__file__).resolve().with_suffix('.svg'))
    args = parser.parse_args()
    font_family = select_font_family()
    with plt.rc_context(font_rc_params(font_family)):
        make_figure(args.output)
    print_font_family(font_family)
