"""Shared geometry, plotting style, and SVG output for Hough figures."""
from contextlib import contextmanager
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from plot_style import (
    BLUE, FRAME, INK, ORANGE, font_rc_params, print_font_family,
    select_font_family,
)

OUTPUT_DIR = Path(__file__).resolve().parent
PURPLE, GREEN, GOLD = '#704299', '#579442', '#d4a000'


@contextmanager
def figure_style():
    """Use a consistent font, palette, and stable SVG identifiers."""
    font_family = select_font_family()
    with plt.rc_context({
        **font_rc_params(font_family),
        'svg.hashsalt': 'hough_transform',
        'text.color': INK,
        'axes.labelcolor': INK,
        'axes.edgecolor': FRAME,
        'xtick.color': INK,
        'ytick.color': INK,
    }):
        yield
    print_font_family(font_family)


def normal_form(start, end):
    """Return the Hesse-normal parameters of the line through two points."""
    direction = np.asarray(end) - np.asarray(start)
    normal = np.array([-direction[1], direction[0]], dtype=float)
    normal /= np.linalg.norm(normal)
    theta = np.arctan2(normal[1], normal[0]) % np.pi
    radius = np.dot(start, [np.cos(theta), np.sin(theta)])
    return theta, radius


def style_axis(ax):
    """Apply the shared visual treatment to an axis."""
    ax.grid(color=FRAME, alpha=0.2, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10)


def voting_axes():
    """Create paired image-space and Hough-space axes."""
    return plt.subplots(
        1, 2, figsize=(11.5, 4.8),
        gridspec_kw={'width_ratios': [1, 1.28]},
    )


def save_voting_figure(fig, image_ax, hough_ax, radius_limit, filename, title):
    """Apply consistent axes and save an editable SVG."""
    image_ax.set(
        xlim=(0, 10), ylim=(0, 10), aspect='equal',
        xlabel='Image x', ylabel='Image y',
    )
    hough_ax.set(
        xlim=(0, np.pi), ylim=(-radius_limit, radius_limit),
        xlabel=r'Normal angle $\theta$ (radians)',
        ylabel=r'Signed distance $r$',
        xticks=[0, np.pi / 2, np.pi],
        xticklabels=['0', r'$\pi/2$', r'$\pi$'],
    )
    image_ax.set_title('Image space', fontsize=15, weight='bold', pad=10)
    hough_ax.set_title('Hough space', fontsize=15, weight='bold', pad=10)
    style_axis(image_ax)
    style_axis(hough_ax)
    fig.suptitle(title, fontsize=18, weight='bold', y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = OUTPUT_DIR / filename
    fig.savefig(
        path, format='svg', bbox_inches='tight',
        metadata={'Date': None},
    )
    plt.close(fig)
    return path
