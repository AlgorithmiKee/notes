#!/usr/bin/env python3
"""Generate roc_curve.svg beside this script.

Usage: python roc_curve.py
Requires: matplotlib, scikit-learn
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import train_test_split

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


def make_figure(output):
    x, y = make_classification(n_samples=100_000, n_features=10,
                               n_classes=2, random_state=42)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, random_state=42)
    model = LogisticRegression().fit(x_train, y_train)
    scores = model.predict_proba(x_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, scores)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, color=BLUE, linewidth=2.5,
            label=f'ROC curve (AUC = {auc(fpr, tpr):.2f})')
    ax.plot([0, 1], [0, 1], color=FRAME, linewidth=1.6,
            linestyle='--', label='Random classifier')
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect='equal')
    ax.grid(color=FRAME, alpha=0.2, linewidth=0.7)
    ax.scatter(0, 1, s=65, color=ORANGE, clip_on=False, zorder=4,
               label='Ideal classifier')
    ax.set_xlabel('False positive rate', fontsize=13)
    ax.set_ylabel('True positive rate', fontsize=13)
    ax.set_title('Receiver operating characteristic', fontsize=15,
                 weight='bold', pad=14)
    ax.legend(loc='lower right', frameon=False, fontsize=11)
    fig.savefig(output, format='svg', bbox_inches='tight', metadata={'Date': None})
    plt.close(fig)


if __name__ == '__main__':
    font_family = select_font_family()
    with plt.rc_context({**font_rc_params(font_family),
                         'svg.hashsalt': 'roc_curve',
                         'text.color': INK, 'axes.labelcolor': INK,
                         'axes.edgecolor': FRAME, 'xtick.color': INK,
                         'ytick.color': INK}):
        make_figure(Path(__file__).resolve().with_suffix('.svg'))
    print_font_family(font_family)
