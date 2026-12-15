#!/usr/bin/env python3
"""Generate the Hesse-normal-form illustration used in hough-transform.md.

Usage: python hough_hesse_normal_form.py [output.svg]
Requires: numpy, matplotlib
"""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from plot_style import (
    BLUE, FRAME, INK, ORANGE, font_rc_params, print_font_family,
    select_font_family,
)

THETA = np.deg2rad(35)
RADIUS = 3.2


def arrow(ax, start, end, **kwargs):
    """Draw an arrow with dimensions measured in data coordinates."""
    patch = FancyArrowPatch(
        start, end, arrowstyle='-|>', mutation_scale=16,
        shrinkA=0, shrinkB=0, **kwargs,
    )
    ax.add_patch(patch)
    return patch


def draw_right_angle(ax, foot, normal, tangent, size=0.23):
    """Mark the right angle between the radius and line tangent."""
    a = foot + size * normal
    b = a + size * tangent
    c = foot + size * tangent
    ax.plot(
        [a[0], b[0], c[0]], [a[1], b[1], c[1]],
        color=FRAME, linewidth=1.4, zorder=2,
    )


def make_figure(output):
    """Draw the line, unit normal, signed distance, and normal angle."""
    fig, ax = plt.subplots(figsize=(7.2, 6.3))
    normal = np.array([np.cos(THETA), np.sin(THETA)])
    tangent = np.array([-normal[1], normal[0]])
    origin = np.zeros(2)
    foot = RADIUS * normal

    for axis_point, direction in (
        ((-1.2, 0), (5.8, 0)),
        ((0, -1.2), (0, 5.8)),
    ):
        arrow(
            ax, axis_point, direction, color=FRAME,
            linewidth=1.1, alpha=0.9, zorder=1,
        )

    line_parameter = np.linspace(-4.8, 4.8, 2)
    line_points = foot[None, :] + line_parameter[:, None] * tangent
    ax.plot(
        line_points[:, 0], line_points[:, 1],
        color='black', linewidth=3.0, zorder=2,
    )

    arrow(
        ax, origin, foot, color=ORANGE,
        linewidth=2.4, zorder=4,
    )
    arrow(
        ax, foot, foot + normal, color=ORANGE,
        linewidth=2.2, zorder=4,
    )
    draw_right_angle(ax, foot, normal, -tangent)

    ax.scatter(*origin, s=48, color=INK, zorder=5)
    ax.scatter(*foot, s=58, color=BLUE, edgecolors='white',
               linewidths=0.8, zorder=5)

    angle_arc = Arc(
        origin, 1.55, 1.55,
        theta1=0, theta2=np.degrees(THETA),
        color=BLUE, linewidth=1.8, zorder=3,
    )
    ax.add_patch(angle_arc)
    ax.text(
        0.83 * np.cos(THETA / 2), 0.83 * np.sin(THETA / 2),
        r'$\theta$', color=BLUE, fontsize=15, ha='center', va='center',
    )
    ax.text(
        *foot / 2 + np.array([-0.12, 0.22]),
        r'$r$', color=ORANGE, fontsize=16, ha='center', va='center',
    )
    ax.text(
        *(foot + 0.58 * normal + 0.18 * tangent),
        r'$n_\theta$', color=ORANGE, fontsize=15,
        ha='left', va='center',
    )
    ax.text(
        *(foot + 2.0 * tangent + 0.16 * normal),
        r'$L_{\theta,r}:\ x\cos\theta+y\sin\theta=r$',
        color=INK, fontsize=14, ha='center', va='bottom',
        rotation=np.degrees(np.arctan2(tangent[1], tangent[0])) - 180,
        rotation_mode='anchor',
    )
    ax.text(-0.15, -0.13, r'$O$', fontsize=13,
            ha='right', va='top')
    ax.text(*(foot - 0.5 * tangent + 0.2 * normal),
            r'$P=rn_\theta$', fontsize=13,
            ha='left', va='top')
    ax.text(5.72, -0.13, '$x$', fontsize=13, ha='right', va='top')
    ax.text(-0.13, 5.68, '$y$', fontsize=13, ha='right', va='bottom')

    ax.set(
        xlim=(-1.2, 5.8), ylim=(-1.2, 5.8), aspect='equal',
    )
    ax.set_axis_off()
    fig.tight_layout(pad=0.8)
    fig.savefig(
        output, format='svg', bbox_inches='tight',
        metadata={'Date': None},
    )
    plt.close(fig)


def make_nonuniqueness_figure(output):
    """Show the two signed-normal representations of the same line."""
    fig, ax = plt.subplots(figsize=(8.4, 6.3))
    normal = np.array([np.cos(THETA), np.sin(THETA)])
    opposite_normal = -normal
    tangent = np.array([-normal[1], normal[0]])
    origin = np.zeros(2)
    foot = RADIUS * normal
    normal_origin = foot + 1.55 * tangent

    for axis_point, direction in (
        ((-1.2, 0), (5.8, 0)),
        ((0, -1.2), (0, 5.8)),
    ):
        arrow(
            ax, axis_point, direction, color=FRAME,
            linewidth=1.1, alpha=0.9, zorder=1,
        )

    line_parameter = np.linspace(-4.8, 4.8, 2)
    line_points = foot[None, :] + line_parameter[:, None] * tangent
    ax.plot(
        line_points[:, 0], line_points[:, 1],
        color='black', linewidth=3.0, zorder=2,
    )
    arrow(
        ax, origin, foot, color=ORANGE,
        linewidth=2.4, zorder=4,
    )
    arrow(
        ax, normal_origin, normal_origin + normal,
        color=ORANGE, linewidth=2.4, zorder=4,
    )
    arrow(
        ax, normal_origin, normal_origin + opposite_normal,
        color=BLUE, linewidth=2.4, zorder=4,
    )
    ax.scatter(*origin, s=48, color=INK, zorder=5)
    ax.scatter(*foot, s=58, color=BLUE, edgecolors='white',
               linewidths=0.8, zorder=5)
    ax.scatter(*normal_origin, s=35, color=INK, zorder=5)

    normal_angle = Arc(
        origin, 1.55, 1.55,
        theta1=0, theta2=np.degrees(THETA),
        color=ORANGE, linewidth=1.8, zorder=3,
    )
    opposite_angle = Arc(
        origin, 2.25, 2.25,
        theta1=0, theta2=np.degrees(THETA + np.pi),
        color=BLUE, linewidth=1.8, linestyle='--', zorder=3,
    )
    ax.add_patch(normal_angle)
    ax.add_patch(opposite_angle)

    ax.text(
        0.82 * np.cos(THETA / 2), 0.82 * np.sin(THETA / 2),
        r'$\theta$', color=ORANGE, fontsize=14,
        ha='center', va='center',
    )
    ax.text(
        -0.55, 1.25, r'$\theta+\pi$', color=BLUE, fontsize=14,
        ha='center', va='center',
    )
    ax.text(
        2.25, -0.65,
        r'$r\,n_\theta=(-r)\,n_{\theta+\pi}$',
        color=INK, fontsize=14, ha='center', va='center',
        bbox={
            'facecolor': 'white',
            'edgecolor': 'none',
            'alpha': 0.88,
            'pad': 2,
        },
    )
    ax.text(
        *(normal_origin + 0.58 * normal + 0.16 * tangent),
        r'$n_\theta$', color=ORANGE, fontsize=14,
        ha='left', va='center',
    )
    ax.text(
        *(normal_origin + 0.8 * opposite_normal + 0.35 * tangent),
        r'$n_{\theta+\pi}=-n_\theta$',
        color=BLUE, fontsize=14, ha='right', va='center',
    )
    ax.text(
        *(foot - 0.85 * tangent - 0.25 * normal),
        r'$L_{\theta,r}=L_{\theta+\pi,-r}$',
        color=INK, fontsize=14, ha='left', va='bottom',
        rotation=np.degrees(np.arctan2(tangent[1], tangent[0])) - 180,
        rotation_mode='anchor',
    )
    ax.text(
        2.0, 5.35, r'$(\theta,r)$',
        color=ORANGE, fontsize=14, ha='left', va='top',
    )
    ax.text(
        3.6, 5.35, r'$(\theta+\pi,-r)$',
        color=BLUE, fontsize=14, ha='left', va='top',
    )
    ax.text(
        2.0, 4.9, 'represent the same\nunoriented line',
        fontsize=14, ha='left', va='top',
    )
    ax.text(-0.15, -0.13, r'$O$', fontsize=13,
            ha='right', va='top')
    ax.text(5.72, -0.13, '$x$', fontsize=13, ha='right', va='top')
    ax.text(-0.13, 5.68, '$y$', fontsize=13, ha='right', va='bottom')

    ax.set(xlim=(-1.2, 5.8), ylim=(-1.2, 5.8), aspect='equal')
    ax.set_axis_off()
    fig.tight_layout(pad=0.8)
    fig.savefig(
        output, format='svg', bbox_inches='tight',
        metadata={'Date': None},
    )
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'output', nargs='?', type=Path,
        default=Path(__file__).resolve().with_name(
            'hough_hesse_normal_form.svg'
        ),
    )
    args = parser.parse_args()
    font_family = select_font_family()
    with plt.rc_context({
        **font_rc_params(font_family),
        'svg.hashsalt': 'hough_hesse_normal_form',
        'text.color': INK,
    }):
        make_figure(args.output)
        make_nonuniqueness_figure(
            args.output.with_name('hough_hesse_nonuniqueness.svg')
        )
    print_font_family(font_family)
