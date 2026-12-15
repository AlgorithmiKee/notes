"""Illustrate how image points vote in Hough space."""
import numpy as np
from matplotlib.collections import LineCollection

if __package__:
    from . import hough_common as common
else:
    import hough_common as common


def draw_voting_family(image_ax, hough_ax, point, half_length, line_color,
                       curve_color, label=None, disk_id=None):
    """Match each centered segment to its vote using the same opacity."""
    angle_edges = np.linspace(0, np.pi, 49)
    opacities = np.linspace(0.95, 0.08, len(angle_edges) - 1)
    lines = []
    for left, right, opacity in zip(
        angle_edges[:-1], angle_edges[1:], opacities,
    ):
        angle = (left + right) / 2
        tangent = np.array([-np.sin(angle), np.cos(angle)])
        line = point + np.array([-half_length, half_length])[:, None] * tangent
        if disk_id:
            lines.append(line)
        else:
            image_ax.plot(*line.T, color=line_color, linewidth=1.3, alpha=opacity)

        curve_angles = np.linspace(left, right, 16)
        radii = (
            point[0] * np.cos(curve_angles)
            + point[1] * np.sin(curve_angles)
        )
        hough_ax.plot(
            curve_angles, radii, color=curve_color,
            linewidth=3.0, alpha=opacity, solid_capstyle='butt',
            label=label if left == 0 else None,
        )
        radius = point @ np.array([np.cos(angle), np.sin(angle)])
        hough_ax.scatter(
            angle, radius, s=12, color=curve_color,
            alpha=opacity, edgecolors='none', zorder=4,
        )

    if disk_id:
        image_ax.add_collection(LineCollection(
            lines, colors=line_color, linewidths=1.3, alpha=opacities,
            gid=disk_id, zorder=2,
        ))


def fade_disk_edges(path, disk_ids):
    """Apply one radial SVG mask per disk, preserving editable vector lines."""
    svg = path.read_text()
    mask = """<radialGradient id="disk-fade">
   <stop offset="45%" stop-color="white"/>
   <stop offset="65%" stop-color="white" stop-opacity="0.8"/>
   <stop offset="90%" stop-color="white" stop-opacity="0.1"/>
   <stop offset="100%" stop-color="white" stop-opacity="0"/>
  </radialGradient>
  <mask id="disk-mask" maskContentUnits="objectBoundingBox">
   <rect width="1" height="1" fill="url(#disk-fade)"/>
  </mask>"""
    svg = svg.replace('<defs>', '<defs>\n  ' + mask, 1)
    for disk_id in disk_ids:
        group = f'<g id="{disk_id}"'
        svg = svg.replace(group, group + ' mask="url(#disk-mask)"', 1)
    path.write_text(svg)


def draw_single_point_voting():
    """Match sample lines through one point to points on its voting curve."""
    fig, (image_ax, hough_ax) = common.voting_axes()
    point = np.array([4.0, 4.0])
    hough_ax.text(
        0.06, 0.06, r'$V(x_0,y_0):\ r=x_0\cos\theta+y_0\sin\theta$',
        transform=hough_ax.transAxes, fontsize=11, color=common.ORANGE,
    )

    draw_voting_family(image_ax, hough_ax, point, 15, common.BLUE, common.ORANGE)
    image_ax.scatter(*point, s=65, color=common.INK, zorder=5)
    image_ax.annotate(
        r'$(x_0,y_0)$', point, xytext=(10, -22),
        textcoords='offset points', fontsize=12,
        bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.9},
    )
    common.save_voting_figure(
        fig, image_ax, hough_ax, np.linalg.norm(point) * 1.2,
        'hough_single_point_voting.svg',
        'One point: a family of lines maps to one voting curve',
    )


def draw_shared_line(image_ax, hough_ax, points):
    """Draw the common line and mark its parameters in Hough space."""
    theta_star, radius_star = common.normal_form(points[0], points[-1])
    tangent = points[-1] - points[0]
    tangent /= np.linalg.norm(tangent)
    line = points[0] + np.array([-15, 15])[:, None] * tangent
    image_ax.plot(*line.T, color=common.INK, linewidth=2.5, zorder=3)

    hough_ax.scatter(
        theta_star, radius_star, s=90, color=common.INK,
        edgecolors='white', linewidths=0.8, zorder=5,
    )
    return theta_star, radius_star


def draw_two_point_voting():
    """Show the shared line as the intersection of two voting curves."""
    fig, (image_ax, hough_ax) = common.voting_axes()
    points = np.array([[2.0, 3.0], [8.0, 6.0]])
    theta_star, radius_star = draw_shared_line(image_ax, hough_ax, points)

    for index, (point, color) in enumerate(zip(points, (common.BLUE, common.ORANGE)), start=1):
        draw_voting_family(
            image_ax, hough_ax, point, 1.8, color, color,
            label=rf'$V(x_{index},y_{index})$', disk_id=f'disk-{index}',
        )
        image_ax.scatter(
            *point, s=65, color=color, edgecolors='white',
            linewidths=0.7, zorder=4,
        )
        image_ax.annotate(
            rf'$(x_{index},y_{index})$', point, xytext=(0, 46),
            textcoords='offset points', ha='center', color=color,
            fontsize=12,
        )

    hough_ax.annotate(
        r'$(\theta^*,r^*)$', (theta_star, radius_star),
        xytext=(12, 16), textcoords='offset points', fontsize=12,
    )
    image_ax.text(
        0.05, 0.06, r'$L_{\theta^*,r^*}$: the shared line',
        transform=image_ax.transAxes, fontsize=12,
    )
    hough_ax.legend(loc='lower left', frameon=False, fontsize=11)
    path = common.save_voting_figure(
        fig, image_ax, hough_ax,
        np.linalg.norm(points, axis=1).max() * 1.15,
        'hough_two_point_voting.svg',
        'Two points: the shared line maps to the curve intersection',
    )
    fade_disk_edges(path, ('disk-1', 'disk-2'))


def draw_collinear_point_voting():
    """Compare votes at a trial angle and at the common line's normal."""
    fig, (image_ax, hough_ax) = common.voting_axes()
    colors = (common.BLUE, common.PURPLE, common.GREEN, common.GOLD, common.ORANGE)
    points = np.linspace([1.3, 2.4], [8.7, 7.6], len(colors))
    theta_star, radius_star = draw_shared_line(image_ax, hough_ax, points)
    trial = np.pi / 4
    normal = np.array([np.cos(trial), np.sin(trial)])
    tangent = np.array([-normal[1], normal[0]])
    disk_ids = [f'disk-{i}' for i in range(len(points))]

    for point, color, disk_id in zip(points, colors, disk_ids):
        draw_voting_family(
            image_ax, hough_ax, point, 1.12, color, color, disk_id=disk_id,
        )
        candidate = point + np.array([-1.55, 1.55])[:, None] * tangent
        image_ax.plot(*candidate.T, color=color, linestyle='--', lw=1.6, zorder=3)
        image_ax.scatter(*point, s=72, color=color, edgecolors='white', zorder=4)
        hough_ax.scatter(
            trial, point @ normal, s=60, color=color, edgecolors='white', zorder=5,
        )

    image_ax.plot([], [], '--', color=common.INK, label=r'Parallel lines at $\theta=\pi/4$')
    image_ax.plot([], [], color=common.INK, lw=2.5, label=r'Shared line at $\theta^*$')
    image_ax.legend(loc='lower right', frameon=False, fontsize=11)
    for angle, label in [
        (trial, r'$\pi/4$' + '\n5 distances'),
        (theta_star, r'$\theta^*$' + '\n1 distance'),
    ]:
        hough_ax.axvline(angle, color=common.FRAME, ls='--', lw=1.2, zorder=1)
        hough_ax.text(
            angle, 0.1, label, transform=hough_ax.get_xaxis_transform(),
            ha='center', va='center', fontsize=11,
            bbox=dict(facecolor='white', edgecolor='none'),
        )
    hough_ax.annotate(
        '5 votes at ' + r'$(\theta^*,r^*)$', (theta_star, radius_star),
        xytext=(8, 52), textcoords='offset points', weight='bold', fontsize=12,
        arrowprops=dict(arrowstyle='->', color=common.INK, shrinkB=7),
    )
    path = common.save_voting_figure(
        fig, image_ax, hough_ax, np.linalg.norm(points[-1]) * 1.15,
        'hough_collinear_point_voting.svg',
        'Five collinear points vote for the same line',
    )
    fade_disk_edges(path, disk_ids)
