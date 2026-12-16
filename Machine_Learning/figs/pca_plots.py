#!/usr/bin/env python3
"""Generate the three editable SVG figures used in pca.md.

Usage: python pca_plots.py
Requires: numpy, matplotlib
"""
from io import StringIO
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = OUTPUT_DIR.parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from plot_style import (
    BLUE, FRAME, INK, ORANGE, font_rc_params, print_font_family,
    select_font_family,
)


def canvas(width, height):
    """Use points for both diagram coordinates and type sizes."""
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()
    return fig, ax


def arrow(ax, start, end, color=FRAME, width=1.2, scale=14, zorder=3):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle='-|>', shrinkA=0, shrinkB=0,
        mutation_scale=scale, color=color, linewidth=width, zorder=zorder,
    ))


def projection():
    """Show the projection in a plane spanned by two orthonormal vectors."""
    fig, ax = canvas(438, 320)
    origin = np.array([138, 125])
    # Rotate clockwise in the plane before projecting into the oblique view.
    view = np.array([[86, 32], [-21, 45]])
    angle = np.deg2rad(5)
    c, s = np.cos(angle), np.sin(angle)
    w1, w2 = view @ [c, -s], view @ [s, c]
    a, b = 1.6 * w1, 1.4 * w2
    foot = origin + a + b
    point = foot + [0, 122]

    def plane(s, t):
        return origin + s * w1 + t * w2

    corners = [plane(-1, -1), plane(2.5, -1), plane(2.5, 2), plane(-1, 2)]
    ax.fill(*np.transpose(corners), facecolor=to_rgba(BLUE, 0.06),
            edgecolor=to_rgba(BLUE, 0.48), linewidth=1.1)
    grid = dict(color=BLUE, alpha=0.15, lw=0.8)
    for s in np.arange(-0.5, 2.5, 0.5):
        ax.plot(*np.transpose([plane(s, -1), plane(s, 2)]), **grid)
    for t in np.arange(-0.5, 2, 0.5):
        ax.plot(*np.transpose([plane(-1, t), plane(2.5, t)]), **grid)

    arrow(ax, origin, origin + [0, 166])
    arrow(ax, origin + a, origin + 3.1 * w1)
    arrow(ax, origin, origin - 1.9 * w2)
    ax.text(*origin + [-9, 155], r'$\mathbb{R}^3$', fontsize=15, ha='right')
    ax.text(*origin + [-16, -3], '0', fontsize=13, ha='right', va='top')

    ax.plot(*np.transpose([origin + w1, origin + a, foot, origin + b, origin + w2]),
            color=BLUE, lw=1.2, ls=(0, (4, 3)))
    for basis in (w1, w2):
        arrow(ax, origin, origin + basis, BLUE, 2, 17)
    ax.text(*origin + w1 + [-7, -19], r'$\mathbf{w}_1$', fontsize=15, color=BLUE)
    ax.text(*origin + w2 + [-9, 8], r'$\mathbf{w}_2$', fontsize=15,
            color=BLUE, ha='right')
    ax.text(*plane(1.48, -1) + [0, -17], r'Subspace $W$', fontsize=14,
            color=BLUE, ha='center', va='center',
            rotation=np.degrees(np.arctan2(w1[1], w1[0])))

    ax.plot(*np.transpose([origin, point]), color=INK, lw=2.1)
    ax.plot(*np.transpose([origin, foot]), color=BLUE, lw=2.6)
    ax.plot(*np.transpose([foot, point]), color=ORANGE, lw=2, ls=(0, (4, 3)))
    # Mark the angle between the projection and the residual at x tilde.
    size = 14
    corner = foot + size * (origin - foot) / np.linalg.norm(origin - foot)
    ax.plot(*np.transpose([corner, corner + [0, size], foot + [0, size]]),
            color=ORANGE, lw=1.4)
    for pos, color in [(origin, INK), (point, INK), (foot, BLUE)]:
        ax.scatter(*pos, s=90, color=color, edgecolor='white', lw=1, zorder=4)
    ax.text(*point + [11, 0], r'$\mathbf{x}$', fontsize=17, va='center')
    ax.text(*foot + [12, 0], r'$\tilde{\mathbf{x}} = \mathbf{Wz}$',
            color=BLUE, fontsize=16, va='center')
    ax.text(*(point + foot) / 2 + [12, 0], 'Residual', color=ORANGE,
            fontsize=14, va='center')
    return fig


def encoder_decoder():
    """Illustrate a five-dimensional input encoded by two scores."""
    fig, ax = canvas(540, 258)
    layers = [
        (72, 5, INK, 'Input', r'$\mathbf{x} \in \mathbb{R}^d$'),
        (270, 2, ORANGE, 'Latent space', r'$\mathbf{z} \in \mathbb{R}^k$'),
        (468, 5, BLUE, 'Reconstruction', r'$\tilde{\mathbf{x}} \in \mathbb{R}^d$'),
    ]
    previous = []
    for x, count, color, label, formula in layers:
        ys = 129 + 32 * (np.arange(count) - (count - 1) / 2)
        ax.add_patch(FancyBboxPatch(
            (x - 26, ys[0] - 23), 52, ys[-1] - ys[0] + 46,
            boxstyle='round,pad=0,rounding_size=12',
            facecolor=to_rgba(color, 0.055), edgecolor=to_rgba(color, 0.55),
            linewidth=1.2,
        ))
        for start in previous:
            for y in ys:
                ax.plot([start[0], x], [start[1], y], color=FRAME,
                        alpha=0.55, lw=1.15)
        ax.scatter(np.full(count, x), ys, s=300, color=color,
                   edgecolors='white', linewidths=1.5, zorder=4)
        ax.text(x, 236, label, ha='center', va='center', fontsize=16, weight='bold')
        ax.text(x, 19, formula, ha='center', va='center', fontsize=16, color=color)
        previous = [(x, y) for y in ys]

    for x, label, matrix in [(171, 'Encoder', r'$\mathbf{W}^{\mathrm{T}}$'),
                             (369, 'Decoder', r'$\mathbf{W}$')]:
        ax.text(x, 203, matrix, ha='center', fontsize=16)
        arrow(ax, (x - 39, 193), (x + 39, 193), INK, 1.5)
        ax.text(x, 55, label, ha='center', va='center', fontsize=14)
    return fig


def covariance():
    """Decompose a centered cloud into its two rank-one projections."""
    rng = np.random.default_rng(15)
    points = rng.multivariate_normal([0, 0], [[1, 0.7], [0.7, 0.8]], size=44)
    points -= points.mean(axis=0)
    values, vectors = np.linalg.eigh(points.T @ points / len(points))
    # Order by decreasing variance and orient both arrows to the right.
    vectors *= np.sign(vectors[0])
    u1, u2 = vectors.T[::-1]
    radii = 2 * np.sqrt(values[::-1])
    limit = 1.14 * radii[0]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8))
    fig.subplots_adjust(left=0.012, right=0.988, bottom=0.18, top=0.87, wspace=0.34)
    titles = ['First component', 'Second component', 'Full covariance']
    for ax, title in zip(axes, titles):
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect='equal')
        ax.set_axis_off()
        ax.set_title(title, fontsize=15, weight='bold', pad=12)
        arrow(ax, (-limit, 0), (limit, 0))
        arrow(ax, (0, -limit), (0, limit))
        ax.text(0.98 * limit, -0.08 * limit, '$x$', fontsize=13, ha='right', va='top')
        ax.text(-0.08 * limit, 0.96 * limit, '$y$', fontsize=13, ha='right', va='top')

    full = axes[2]
    full.add_patch(Ellipse(
        (0, 0), *(2 * radii), angle=np.degrees(np.arctan2(u1[1], u1[0])),
        facecolor=to_rgba(FRAME, 0.1), edgecolor=FRAME, linewidth=1.1,
    ))
    full.scatter(*points.T, s=30, color=to_rgba(INK, 0.65),
                 edgecolor='white', lw=0.7, zorder=4)
    full.text(0.5, -0.17, r'$\mathbf{\Sigma}_{\mathbf{x}}$', transform=full.transAxes,
              fontsize=18, ha='center', va='center')
    components = zip(axes[:2], (u1, u2), radii, (BLUE, ORANGE))
    for i, (ax, u, radius, color) in enumerate(components, 1):
        projected = np.outer(points @ u, u)
        tip = radius * u
        ax.plot(*np.transpose([-tip, tip]), color=color, lw=2, zorder=4)
        ax.scatter(*projected.T, s=46, color=color, edgecolor='white', lw=0.8, zorder=5)
        end = tip + 0.19 * radii[0] * u
        arrow(ax, tip, end, color, 2.2, 16, zorder=6)
        arrow(full, (0, 0), end, color, 2.2, 16, zorder=6)
        for panel in (ax, full):
            panel.annotate(rf'$\mathbf{{u}}_{i}$', end, xytext=(5, 0),
                           textcoords='offset points', color=color, fontsize=15, va='center')
        vector = rf'\mathbf{{u}}_{i}'
        formula = rf'$\lambda_{i}\,{vector}{vector}' + r'^{\mathrm{T}}$'
        ax.text(0.5, -0.17, formula,
                transform=ax.transAxes, ha='center', va='center', color=color, fontsize=18)

    for left, right, symbol in zip(axes, axes[1:], ['+', '=']):
        x = (left.get_position().x1 + right.get_position().x0) / 2
        fig.text(x, 0.525, symbol, ha='center', va='center', fontsize=29, weight='bold')
    return fig


if __name__ == '__main__':
    font_family = select_font_family()
    with plt.rc_context({**font_rc_params(font_family),
                         'mathtext.fontset': 'custom',
                         'mathtext.rm': font_family,
                         'mathtext.it': 'DejaVu Sans:italic',
                         'mathtext.bf': f'{font_family}:bold',
                         'mathtext.cal': font_family,
                         'mathtext.fallback': 'stix',
                         'svg.hashsalt': 'pca', 'text.color': INK}):
        for draw, filename in [
            (projection, 'pca_ortho_principle.svg'),
            (encoder_decoder, 'pca_encoder_decoder.svg'),
            (covariance, 'cov_mtx_EVD.svg'),
        ]:
            fig = draw()
            svg = StringIO()
            fig.savefig(svg, format='svg', bbox_inches='tight', metadata={'Date': None})
            plt.close(fig)
            # Matplotlib leaves trailing spaces on multiline path coordinates.
            (OUTPUT_DIR / filename).write_text(svg.getvalue().replace(' \n', '\n'),
                                               encoding='utf-8')
    print_font_family(font_family)
