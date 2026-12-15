"""Shared visual style for Matplotlib figure scripts."""
import sys

import matplotlib
from matplotlib import font_manager

BLUE, ORANGE = '#347ff0', '#ed580e'
INK, FRAME = '#202428', '#929aa4'


def select_font_family():
    """Return Arial, Helvetica, the system font, or Matplotlib's default."""
    available = {font.name.casefold() for font in font_manager.fontManager.ttflist}
    if sys.platform == 'win32':
        preferred = ('Arial', 'Helvetica', 'Segoe UI')
    elif sys.platform == 'darwin':
        preferred = ('Arial', 'Helvetica', 'SF Pro Text', 'Helvetica Neue')
    else:
        preferred = ('Arial', 'Helvetica', 'Noto Sans', 'Ubuntu', 'Cantarell')

    for family in preferred:
        if family.casefold() in available:
            return family

    default_path = font_manager.findfont(
        font_manager.FontProperties(
            family=matplotlib.rcParamsDefault['font.family']
        )
    )
    return font_manager.FontProperties(fname=default_path).get_name()


def font_rc_params(font_family):
    """Return shared Matplotlib settings for editable SVG text."""
    return {'font.family': font_family, 'svg.fonttype': 'none'}


def print_font_family(font_family):
    """Report the single font configured for a figure."""
    print(f'Font used: {font_family}')
