#!/usr/bin/env python3
"""Generate the editable SVGs for bayes-linear-regression.md.

Usage: python blr_plots.py
Requires: matplotlib, numpy, scipy
"""
from io import StringIO
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

OUTPUT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = OUTPUT_DIR.parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from plot_style import (
    BLUE, FRAME, INK, ORANGE, font_rc_params, print_font_family,
    select_font_family,
)


X = np.array([0.5, -1.0, 1.0, -0.5])
Y = np.array([0.6, -1.8, 1.0, -0.4])
SIGMA = 0.5


def posterior(n):
    """Slope distribution after the first n observations, starting at N(0, 1)."""
    x, y = X[:n], Y[:n]
    variance = 1 / (1 + x @ x / SIGMA**2)
    mean = variance * (x @ y) / SIGMA**2
    return norm(loc=mean, scale=np.sqrt(variance))


def observations(ax, n):
    ax.scatter(X[:n], Y[:n], s=62, color=INK, edgecolor='white', lw=1, zorder=5)


def shade_slopes(ax, x, slope):
    """Layer translucent bands up to the 90% interval, darkest at the mean."""
    mean = slope.mean() * x
    sd = slope.std() * np.abs(x)
    # Equal steps in relative Gaussian density keep the gradient in vector form.
    edge = np.exp(-0.5 * norm.ppf(0.95)**2)
    for level in np.linspace(edge, 1, 10, endpoint=False):
        radius = np.sqrt(-2 * np.log(level)) * sd
        ax.fill_between(x, mean - radius, mean + radius, color=BLUE,
                        alpha=0.02, lw=0, zorder=1)


def slope_update():
    fig, axes = plt.subplots(3, 2, figsize=(9.4, 7.6), sharex='col', sharey='col')
    fig.subplots_adjust(hspace=0.11, wspace=0.2)
    axes[0, 0].set_title('Slope density', pad=12)
    axes[0, 1].set_title('Regression lines', pad=12)
    w = np.linspace(-3, 3, 401)
    x = np.array([-1.5, 0, 1.5])
    for (density, lines), n in zip(axes, [0, 1, len(X)]):
        slope = posterior(n)
        density.set(xlim=(-3, 3), ylim=(0, 1.45), yticks=[0, 0.5, 1])
        density.plot(w, slope.pdf(w), color=BLUE, lw=2)
        density.fill_between(w, slope.pdf(w), color=BLUE, alpha=0.09)
        density.text(0.05, 0.9, 'Prior' if n == 0 else f'Posterior ($n = {n}$)',
                     transform=density.transAxes, va='top', weight='bold', fontsize=13)
        density.text(0.05, 0.7, f'Mean = {slope.mean():.1f}\nSD = {slope.std():.2f}',
                     transform=density.transAxes, va='top', fontsize=11, linespacing=1.35)

        lines.set(xlim=(-1.5, 1.5), ylim=(-3, 3), xticks=[-1, 0, 1], yticks=[-2, 0, 2])
        shade_slopes(lines, x, slope)
        # Each marked quantile selects one slope for the entire line.
        for q in [0.05, 0.95, 0.25, 0.75, 0.5]:
            weight = slope.ppf(q)
            color = ORANGE if q == 0.5 else BLUE
            alpha = 0.5 if q in (0.05, 0.95) else 1
            density.scatter(weight, slope.pdf(weight), s=56, color=color, alpha=alpha,
                            edgecolor='white', lw=1, zorder=4)
            lines.plot(x, weight * x, color=color, alpha=alpha, lw=2.4 if q == 0.5 else 1.6)
        observations(lines, n)

    axes[-1, 0].set_xlabel('Slope $w$')
    axes[-1, 1].set_xlabel('Input $x$')
    axes[1, 0].set_ylabel('Probability density')
    axes[1, 1].set_ylabel('$f(x) = wx$')
    return fig


def prediction():
    fig, (bands, density) = plt.subplots(1, 2, figsize=(9.4, 4.7), sharey=True,
                                         gridspec_kw={'width_ratios': [2, 1], 'wspace': 0.06})
    slope = posterior(len(X))
    test_x = 3
    x = np.linspace(-1.5, test_x, 301)
    mean = slope.mean() * x
    sd = np.sqrt(SIGMA**2 + x**2 * slope.var())
    z = norm.ppf(0.975)
    bands.set_title('Pointwise 95% intervals', pad=12)
    bands.set(xlim=(x[0], x[-1]), xticks=[-1, 0, 1, 2, 3], ylim=(-3.2, 6.5))
    bands.set_xlabel(r'Input $x_\ast$', math_fontfamily='stix')
    bands.set_ylabel(r'Label $y_\ast$', math_fontfamily='stix')
    bands.fill_between(x, mean - z * sd, mean + z * sd, color=BLUE, alpha=0.15)
    for sign in (-1, 1):
        bands.plot(x, mean + sign * z * sd, color=BLUE, lw=1.8)
        bands.plot(x, mean + sign * z * SIGMA, color=ORANGE, lw=1.8, ls='--')
    bands.plot(x, mean, color=INK, lw=1.7)
    observations(bands, len(X))

    # The right panel takes a vertical slice through the left panel at test_x.
    y = np.linspace(*bands.get_ylim(), 401)
    density.set_title(rf'Density at $x_\ast = {test_x}$', math_fontfamily='stix', pad=12)
    density.set(xlim=(0, 0.88), xticks=[0, 0.4, 0.8], xlabel='Probability density')
    full = norm.pdf(y, mean[-1], sd[-1])
    density.fill_betweenx(y, full, color=BLUE, alpha=0.15)
    density.plot(full, y, color=BLUE, lw=2.2, label='Bayesian')
    density.plot(norm.pdf(y, mean[-1], SIGMA), y, color=ORANGE, ls='--', lw=2.2,
                 label='MAP plug-in')
    density.hlines(mean[-1], 0, norm.pdf(mean[-1], mean[-1], SIGMA),
                   color=INK, lw=1.7, label='Shared mean')
    density.legend(loc='lower center', frameon=False, fontsize=11)
    return fig


if __name__ == '__main__':
    font_family = select_font_family()
    with plt.rc_context({**font_rc_params(font_family),
                         'svg.hashsalt': 'blr_plots',
                         'text.color': INK, 'axes.labelcolor': INK,
                         'axes.edgecolor': FRAME, 'xtick.color': INK, 'ytick.color': INK,
                         'axes.grid': True, 'axes.axisbelow': True,
                         'grid.color': FRAME, 'grid.alpha': 0.2, 'grid.linewidth': 0.7,
                         'axes.titlesize': 15, 'axes.titleweight': 'bold',
                         'axes.labelsize': 13, 'font.size': 11}):
        for draw, filename in [
            (slope_update, 'blr_slope_update.svg'),
            (prediction, 'blr_prediction.svg'),
        ]:
            fig = draw()
            svg = StringIO()
            fig.savefig(svg, format='svg', bbox_inches='tight', metadata={'Date': None})
            plt.close(fig)
            (OUTPUT_DIR / filename).write_text(svg.getvalue().replace(' \n', '\n'),
                                               encoding='utf-8')
    print_font_family(font_family)
