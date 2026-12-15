"""Production-grade visualization, live planning dashboard, and execution animations."""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
from typing import List, Optional, Tuple, Union

from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from lqr_cbf_rrt_star.config import PlanningSnapshot, PlanResult, SystemType
from lqr_cbf_rrt_star.env import Environment
from lqr_cbf_rrt_star.mpc_tracker import MPCTrackResult
from lqr_cbf_rrt_star.rrt_star import LQRCBFRRTStar


@dataclass(frozen=True)
class PlotTheme:
    """Cohesive visual styling palette for light and dark presentation modes."""

    name: str
    figure_bg: str
    panel_bg: str
    card_bg: str
    card_border: str
    grid_color: str
    spine_color: str
    text_primary: str
    text_secondary: str
    text_muted: str
    obstacle_fill: str
    obstacle_edge: str
    obstacle_shadow: str
    margin_fill: str
    margin_edge: str
    boundary_edge: str
    tree_color: str
    tree_alpha: float
    path_color: str
    path_glow: str
    waypoint_color: str
    mpc_color: str
    horizon_color: str
    start_color: str
    goal_color: str
    clearance_color: str
    safety_line_color: str
    speed_color: str
    u0_color: str
    u1_color: str
    kde_cmap: str
    robot_fill: str
    robot_edge: str
    badge_ok_bg: str
    badge_ok_fg: str
    badge_fail_bg: str
    badge_fail_fg: str


LIGHT_THEME = PlotTheme(
    name="light",
    figure_bg="#F8FAFC",
    panel_bg="#FFFFFF",
    card_bg="#FFFFFF",
    card_border="#E2E8F0",
    grid_color="#E2E8F0",
    spine_color="#CBD5E1",
    text_primary="#0F172A",
    text_secondary="#334155",
    text_muted="#64748B",
    obstacle_fill="#334155",
    obstacle_edge="#0F172A",
    obstacle_shadow="#94A3B8",
    margin_fill="#F59E0B",
    margin_edge="#D97706",
    boundary_edge="#94A3B8",
    tree_color="#0D9488",
    tree_alpha=0.22,
    path_color="#2563EB",
    path_glow="#60A5FA",
    waypoint_color="#1E3A8A",
    mpc_color="#EA580C",
    horizon_color="#F59E0B",
    start_color="#10B981",
    goal_color="#E11D48",
    clearance_color="#059669",
    safety_line_color="#DC2626",
    speed_color="#0284C7",
    u0_color="#4F46E5",
    u1_color="#D97706",
    kde_cmap="Blues",
    robot_fill="#2563EB",
    robot_edge="#FFFFFF",
    badge_ok_bg="#DCFCE7",
    badge_ok_fg="#166534",
    badge_fail_bg="#FEE2E2",
    badge_fail_fg="#991B1B",
)

DARK_THEME = PlotTheme(
    name="dark",
    figure_bg="#0B1120",
    panel_bg="#111827",
    card_bg="#162033",
    card_border="#24324A",
    grid_color="#1E293B",
    spine_color="#334155",
    text_primary="#F1F5F9",
    text_secondary="#CBD5E1",
    text_muted="#94A3B8",
    obstacle_fill="#334155",
    obstacle_edge="#64748B",
    obstacle_shadow="#020617",
    margin_fill="#F59E0B",
    margin_edge="#FBBF24",
    boundary_edge="#475569",
    tree_color="#2DD4BF",
    tree_alpha=0.20,
    path_color="#38BDF8",
    path_glow="#0284C7",
    waypoint_color="#E0F2FE",
    mpc_color="#FB923C",
    horizon_color="#FACC15",
    start_color="#34D399",
    goal_color="#FB7185",
    clearance_color="#34D399",
    safety_line_color="#F87171",
    speed_color="#38BDF8",
    u0_color="#818CF8",
    u1_color="#FBBF24",
    kde_cmap="Blues_r",
    robot_fill="#38BDF8",
    robot_edge="#0F172A",
    badge_ok_bg="#064E3B",
    badge_ok_fg="#6EE7B7",
    badge_fail_bg="#7F1D1D",
    badge_fail_fg="#FCA5A5",
)


def get_theme(name: str = "light") -> PlotTheme:
    """Resolve a theme name ('light' or 'dark') to a PlotTheme."""
    if name.lower() == "dark":
        return DARK_THEME
    if name.lower() == "light":
        return LIGHT_THEME
    raise ValueError(f"Unknown theme '{name}'. Choose 'light' or 'dark'.")


def _style_axis(ax: plt.Axes, theme: PlotTheme, grid: bool = True) -> None:
    ax.set_facecolor(theme.panel_bg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(theme.spine_color)
    ax.spines["bottom"].set_color(theme.spine_color)
    ax.tick_params(colors=theme.text_muted, labelsize=8.5)
    ax.xaxis.label.set_color(theme.text_secondary)
    ax.yaxis.label.set_color(theme.text_secondary)
    ax.title.set_color(theme.text_primary)
    if grid:
        ax.grid(True, linestyle="--", linewidth=0.6, color=theme.grid_color, alpha=0.85)
        ax.set_axisbelow(True)


def _draw_environment(
    ax: plt.Axes,
    env: Environment,
    safety_margin: float,
    theme: PlotTheme,
) -> None:
    """Draw workspace safety perimeter and layered obstacles with CBF safety halos."""
    _style_axis(ax, theme, grid=True)

    # Inner workspace safety perimeter
    if safety_margin > 0:
        inner = patches.Rectangle(
            (env.x_range[0] + safety_margin, env.y_range[0] + safety_margin),
            (env.x_range[1] - env.x_range[0]) - 2.0 * safety_margin,
            (env.y_range[1] - env.y_range[0]) - 2.0 * safety_margin,
            edgecolor=theme.boundary_edge,
            facecolor="none",
            linestyle=":",
            linewidth=1.0,
            alpha=0.8,
            zorder=1,
        )
        ax.add_patch(inner)

    shadow_dx, shadow_dy = 0.25, -0.25
    for idx, obs in enumerate(env.circle_obstacles):
        if safety_margin > 0:
            ax.add_patch(
                patches.Circle(
                    (obs.x, obs.y),
                    obs.radius + safety_margin,
                    edgecolor=theme.margin_edge,
                    facecolor=theme.margin_fill,
                    linestyle="--",
                    linewidth=1.0,
                    alpha=0.14,
                    zorder=2,
                    label="CBF safety margin" if idx == 0 else None,
                )
            )
            ax.add_patch(
                patches.Circle(
                    (obs.x, obs.y),
                    obs.radius + safety_margin,
                    edgecolor=theme.margin_edge,
                    facecolor="none",
                    linestyle="--",
                    linewidth=0.9,
                    alpha=0.65,
                    zorder=2,
                )
            )
        ax.add_patch(
            patches.Circle(
                (obs.x + shadow_dx, obs.y + shadow_dy),
                obs.radius,
                edgecolor="none",
                facecolor=theme.obstacle_shadow,
                alpha=0.28,
                zorder=2.5,
            )
        )
        ax.add_patch(
            patches.Circle(
                (obs.x, obs.y),
                obs.radius,
                edgecolor=theme.obstacle_edge,
                facecolor=theme.obstacle_fill,
                linewidth=1.2,
                zorder=3,
                label="Obstacle" if idx == 0 else None,
            )
        )

    for idx, rect in enumerate(env.rectangle_obstacles):
        if safety_margin > 0:
            ax.add_patch(
                patches.Rectangle(
                    (rect.x - safety_margin, rect.y - safety_margin),
                    rect.width + 2.0 * safety_margin,
                    rect.height + 2.0 * safety_margin,
                    edgecolor=theme.margin_edge,
                    facecolor=theme.margin_fill,
                    linestyle="--",
                    linewidth=0.9,
                    alpha=0.14,
                    zorder=2,
                )
            )
        ax.add_patch(
            patches.Rectangle(
                (rect.x + shadow_dx, rect.y + shadow_dy),
                rect.width,
                rect.height,
                edgecolor="none",
                facecolor=theme.obstacle_shadow,
                alpha=0.28,
                zorder=2.5,
            )
        )
        ax.add_patch(
            patches.Rectangle(
                (rect.x, rect.y),
                rect.width,
                rect.height,
                edgecolor=theme.obstacle_edge,
                facecolor=theme.obstacle_fill,
                linewidth=1.2,
                zorder=3,
                label="Obstacle" if (idx == 0 and not env.circle_obstacles) else None,
            )
        )

    ax.set_xlim(env.x_range[0], env.x_range[1])
    ax.set_ylim(env.y_range[0], env.y_range[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X Position [m]", fontsize=9, fontweight="normal")
    ax.set_ylabel("Y Position [m]", fontsize=9, fontweight="normal")


def _draw_endpoints(
    ax: plt.Axes,
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    goal_radius: float,
    theme: PlotTheme,
) -> None:
    """Draw refined start and goal badges with a translucent goal capture zone."""
    # Goal capture zone ring
    ax.add_patch(
        patches.Circle(
            goal_xy,
            goal_radius,
            edgecolor=theme.goal_color,
            facecolor=theme.goal_color,
            alpha=0.05,
            linestyle=":",
            linewidth=0.9,
            zorder=1.5,
        )
    )
    ax.scatter(
        [start_xy[0]],
        [start_xy[1]],
        s=110,
        color=theme.start_color,
        edgecolors=theme.panel_bg,
        linewidths=2.0,
        zorder=9,
        label="Start",
    )
    ax.scatter(
        [goal_xy[0]],
        [goal_xy[1]],
        s=130,
        color=theme.goal_color,
        edgecolors=theme.panel_bg,
        linewidths=2.0,
        zorder=9,
        label="Goal",
    )
    ax.scatter(
        [goal_xy[0]],
        [goal_xy[1]],
        s=22,
        color=theme.panel_bg,
        zorder=9.5,
    )


def _compute_trajectory_telemetry(
    env: Environment,
    states: np.ndarray,
    controls: np.ndarray,
    dt: float,
    system_type: Optional[SystemType] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute time vector, obstacle clearance, speed, and heading along a trajectory."""
    n = states.shape[0]
    times = np.arange(n, dtype=np.float64) * dt

    # Per-point obstacle & wall clearance
    pts = states[:, :2]
    clearances = np.minimum.reduce(
        [
            pts[:, 0] - env.x_range[0],
            env.x_range[1] - pts[:, 0],
            pts[:, 1] - env.y_range[0],
            env.y_range[1] - pts[:, 1],
        ]
    )
    if env.circle_centers.shape[0] > 0:
        diff = pts[:, None, :] - env.circle_centers[None, :, :]
        c_dists = np.hypot(diff[:, :, 0], diff[:, :, 1]) - env.circle_radii[None, :]
        clearances = np.minimum(clearances, np.min(c_dists, axis=1))
    for rect in env.rectangle_obstacles:
        dx = np.maximum(np.maximum(rect.x - pts[:, 0], 0.0), pts[:, 0] - (rect.x + rect.width))
        dy = np.maximum(np.maximum(rect.y - pts[:, 1], 0.0), pts[:, 1] - (rect.y + rect.height))
        clearances = np.minimum(clearances, np.hypot(dx, dy))

    # Instantaneous speed & heading
    headings = np.zeros(n, dtype=np.float64)
    speeds = np.zeros(n, dtype=np.float64)

    if n >= 2:
        dp = np.diff(pts, axis=0)
        seg_headings = np.arctan2(dp[:, 1], dp[:, 0])
        headings[:-1] = seg_headings
        headings[-1] = seg_headings[-1]

    if system_type == SystemType.DOUBLE_INTEGRATOR and states.shape[1] >= 4:
        speeds = np.hypot(states[:, 2], states[:, 3])
    elif system_type == SystemType.UNICYCLE_VELOCITY and states.shape[1] >= 3:
        headings = states[:, 2].copy()
        if controls.shape[0] > 0:
            speeds[:-1] = np.abs(controls[:, 0])
            speeds[-1] = 0.0
    elif system_type == SystemType.UNICYCLE_ACCELERATION and states.shape[1] >= 4:
        speeds = np.abs(states[:, 2])
        headings = states[:, 3].copy()
    elif states.shape[1] == 4 and system_type is None:
        # MPC state [x, y, vx, vy]
        speeds = np.hypot(states[:, 2], states[:, 3])
    else:
        if n >= 2:
            step_speeds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])) / max(dt, 1e-9)
            speeds[:-1] = step_speeds
            speeds[-1] = step_speeds[-1]

    return times, clearances, speeds, headings


def _control_labels(system_type: Optional[SystemType]) -> Tuple[str, str]:
    if system_type == SystemType.SINGLE_INTEGRATOR:
        return ("vx [m/s]", "vy [m/s]")
    if system_type == SystemType.DOUBLE_INTEGRATOR or system_type is None:
        return ("ax [m/s²]", "ay [m/s²]")
    if system_type == SystemType.UNICYCLE_VELOCITY:
        return ("v [m/s]", "ω [rad/s]")
    if system_type == SystemType.UNICYCLE_ACCELERATION:
        return ("a [m/s²]", "ω [rad/s]")
    return ("u₁", "u₂")


def _robot_polygon(x: float, y: float, theta: float, scale: float = 0.85) -> np.ndarray:
    """Create oriented chevron chassis vertices centered at (x, y) facing theta."""
    local = np.array(
        [
            [1.15 * scale, 0.0],
            [-0.75 * scale, 0.65 * scale],
            [-0.40 * scale, 0.0],
            [-0.75 * scale, -0.65 * scale],
        ],
        dtype=np.float64,
    )
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([x, y])


def _render_kpi_card(
    ax: plt.Axes,
    theme: PlotTheme,
    status_ok: bool,
    status_text: str,
    rows: List[Tuple[str, str]],
    progress: Optional[float] = None,
) -> None:
    """Render a crisp, structured executive KPI telemetry card."""
    ax.clear()
    ax.set_facecolor(theme.card_bg)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(theme.card_border)
        spine.set_linewidth(1.1)

    # Header & status pill
    ax.text(
        0.06,
        0.90,
        "PLANNER TELEMETRY",
        fontsize=8.5,
        fontweight="bold",
        color=theme.text_muted,
        va="center",
    )
    badge_bg = theme.badge_ok_bg if status_ok else theme.badge_fail_bg
    badge_fg = theme.badge_ok_fg if status_ok else theme.badge_fail_fg
    ax.text(
        0.94,
        0.90,
        f" {status_text} ",
        fontsize=7.8,
        fontweight="bold",
        color=badge_fg,
        va="center",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=badge_bg, edgecolor="none"),
    )

    # Optional progress bar
    top_y = 0.78
    if progress is not None:
        bar_y = 0.78
        bar_h = 0.055
        ax.add_patch(
            patches.FancyBboxPatch(
                (0.06, bar_y - bar_h / 2),
                0.88,
                bar_h,
                boxstyle="round,pad=0.005,rounding_size=0.015",
                facecolor=theme.grid_color,
                edgecolor="none",
            )
        )
        fill_w = max(0.01, min(1.0, progress)) * 0.88
        ax.add_patch(
            patches.FancyBboxPatch(
                (0.06, bar_y - bar_h / 2),
                fill_w,
                bar_h,
                boxstyle="round,pad=0.005,rounding_size=0.015",
                facecolor=theme.path_color,
                edgecolor="none",
            )
        )
        top_y = 0.67

    n_rows = max(1, len(rows))
    y_positions = np.linspace(top_y, 0.09, n_rows)
    for y_pos, (label, value) in zip(y_positions, rows):
        ax.text(
            0.06,
            float(y_pos),
            label,
            fontsize=8.5,
            color=theme.text_muted,
            va="center",
            ha="left",
        )
        ax.text(
            0.94,
            float(y_pos),
            value,
            fontsize=8.8,
            fontweight="bold",
            family="monospace",
            color=theme.text_primary,
            va="center",
            ha="right",
        )


def _capture_figure_rgb(fig: plt.Figure, dpi: int = 120) -> Image.Image:
    """Capture a matplotlib figure to a PIL Image without touching disk."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    buf.seek(0)
    img = Image.open(buf).convert("RGBA")
    img.load()
    buf.close()
    return img


def plot_plan(
    planner: LQRCBFRRTStar,
    result: PlanResult,
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    show_tree: bool = True,
    show_kde: bool = False,
    tracked_states: Optional[np.ndarray] = None,
    mpc_result: Optional[MPCTrackResult] = None,
    theme: str = "light",
    compact: bool = False,
) -> Tuple[plt.Figure, plt.Axes]:
    """Render a production-grade planning summary dashboard (or compact map view)."""
    th = get_theme(theme)
    env = planner.env
    margin = planner.config.cbf.safety_margin
    model_label = planner.config.system_type.value.replace("_", " ").title()

    if mpc_result is not None and tracked_states is None:
        tracked_states = mpc_result.states

    if compact:
        fig, ax_map = plt.subplots(figsize=(10.5, 6.4), facecolor=th.figure_bg)
        ax_kpi = ax_conv = ax_clr = ax_spd = ax_ctrl = None
    else:
        fig = plt.figure(figsize=(15.0, 8.6), facecolor=th.figure_bg)
        gs = GridSpec(
            3,
            3,
            figure=fig,
            height_ratios=[1.15, 1.0, 0.85],
            width_ratios=[1.1, 1.1, 1.0],
            hspace=0.38,
            wspace=0.28,
            left=0.055,
            right=0.975,
            top=0.90,
            bottom=0.075,
        )
        ax_map = fig.add_subplot(gs[0:2, 0:2])
        ax_kpi = fig.add_subplot(gs[0, 2])
        ax_conv = fig.add_subplot(gs[1, 2])
        ax_clr = fig.add_subplot(gs[2, 0])
        ax_spd = fig.add_subplot(gs[2, 1])
        ax_ctrl = fig.add_subplot(gs[2, 2])

    # Main title banner
    main_title = title or f"LQR-CBF-RRT* Motion Planning  ·  {model_label}"
    subtitle = (
        f"QP-Free CBF Safety Verification"
        if not planner.config.solve_qp
        else "CBF-QP Safety Filter (SLSQP)"
    )
    if planner.config.adaptive_sampling.enabled:
        subtitle += "  |  CEM-KDE Adaptive Sampling"
    else:
        subtitle += "  |  Uniform Goal-Biased Sampling"

    if compact:
        ax_map.set_title(f"{main_title}\n{subtitle}", fontsize=12, fontweight="bold", pad=10, color=th.text_primary)
    else:
        fig.suptitle(
            main_title,
            x=0.055,
            y=0.968,
            ha="left",
            fontsize=14,
            fontweight="bold",
            color=th.text_primary,
        )
        fig.text(
            0.055,
            0.932,
            subtitle,
            ha="left",
            fontsize=9.5,
            color=th.text_muted,
        )

    # 1. Main Workspace Map
    _draw_environment(ax_map, env, margin, th)

    if show_kde and planner.adaptive_sampler.is_ready:
        grid_data = planner.adaptive_sampler.evaluate_grid_density()
        if grid_data is not None:
            xx, yy, density = grid_data
            d_max = float(np.max(density))
            if d_max > 0.0:
                levels = np.linspace(0.08 * d_max, d_max, 11)
                ax_map.contourf(
                    xx, yy, density, levels=levels, cmap=th.kde_cmap, alpha=0.34, zorder=0.5
                )
                ax_map.contour(
                    xx,
                    yy,
                    density,
                    levels=levels[::2],
                    cmap=th.kde_cmap,
                    linewidths=0.65,
                    alpha=0.50,
                    zorder=0.6,
                )

    if show_tree and len(planner.nodes) > 1:
        segments = []
        for node in planner.nodes[1:]:
            if node.parent is not None:
                if node.edge_states is not None and node.edge_states.shape[0] > 1:
                    # Subsample long curves for crisp LineCollection rendering
                    pts = node.edge_states[:, :2]
                    stride = max(1, pts.shape[0] // 8)
                    sub = pts[::stride]
                    if not np.array_equal(sub[-1], pts[-1]):
                        sub = np.vstack([sub, pts[-1]])
                    for j in range(sub.shape[0] - 1):
                        segments.append((sub[j], sub[j + 1]))
                else:
                    segments.append(((node.parent.x, node.parent.y), (node.x, node.y)))
        if segments:
            lc = LineCollection(
                segments,
                colors=th.tree_color,
                linewidths=0.75,
                alpha=th.tree_alpha,
                zorder=1.2,
                label="Search tree",
            )
            ax_map.add_collection(lc)

    if result.success and result.trajectory.shape[0] > 1:
        # Outer subtle ribbon glow + sharp core trajectory
        ax_map.plot(
            result.trajectory[:, 0],
            result.trajectory[:, 1],
            color=th.path_glow,
            linewidth=6.0,
            alpha=0.28,
            solid_capstyle="round",
            zorder=5,
        )
        ax_map.plot(
            result.trajectory[:, 0],
            result.trajectory[:, 1],
            color=th.path_color,
            linewidth=2.4,
            solid_capstyle="round",
            label=f"Planned path ({result.path_length:.2f} m)",
            zorder=6,
        )
        # Directional heading chevrons along path
        n_pts = result.trajectory.shape[0]
        arrow_indices = np.linspace(max(1, n_pts // 10), n_pts - 2, min(8, max(1, n_pts // 12)), dtype=int)
        for idx in arrow_indices:
            p0 = result.trajectory[idx - 1, :2]
            p1 = result.trajectory[idx + 1, :2]
            dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
            norm = math.hypot(dx, dy)
            if norm > 1e-6:
                ax_map.annotate(
                    "",
                    xy=(result.trajectory[idx, 0] + 0.55 * dx / norm, result.trajectory[idx, 1] + 0.55 * dy / norm),
                    xytext=(result.trajectory[idx, 0], result.trajectory[idx, 1]),
                    arrowprops=dict(arrowstyle="-|>", color=th.path_color, lw=1.3, mutation_scale=10),
                    zorder=6.5,
                )
        ax_map.scatter(
            result.waypoints[1:-1, 0],
            result.waypoints[1:-1, 1],
            s=22,
            color=th.panel_bg,
            edgecolors=th.waypoint_color,
            linewidths=1.2,
            zorder=7,
            label="Tree waypoints",
        )

    if tracked_states is not None and tracked_states.shape[0] > 1:
        ax_map.plot(
            tracked_states[:, 0],
            tracked_states[:, 1],
            color=th.mpc_color,
            linestyle="--",
            linewidth=2.0,
            label="MPC tracked",
            zorder=7.5,
        )

    _draw_endpoints(
        ax_map,
        (float(planner.start_state[0]), float(planner.start_state[1])),
        (float(planner.goal_state[0]), float(planner.goal_state[1])),
        planner.config.goal_radius,
        th,
    )

    leg = ax_map.legend(
        loc="upper left",
        fontsize=8.2,
        frameon=True,
        facecolor=th.card_bg,
        edgecolor=th.card_border,
        framealpha=0.92,
        ncol=2,
    )
    for txt in leg.get_texts():
        txt.set_color(th.text_secondary)

    # Multi-panel telemetry widgets
    if not compact and ax_kpi is not None:
        straight = math.hypot(
            float(planner.goal_state[0] - planner.start_state[0]),
            float(planner.goal_state[1] - planner.start_state[1]),
        )
        total_cache = result.gain_cache_hits + result.gain_cache_misses
        hit_pct = 100.0 * result.gain_cache_hits / total_cache if total_cache > 0 else 0.0
        min_clr = env.min_clearance(result.trajectory) if result.success else float("nan")
        stretch = result.path_length / straight if (result.success and straight > 0) else float("nan")

        kpi_rows = [
            ("Iterations / Nodes", f"{result.iterations:,} / {result.tree_size:,}"),
            ("Path Length", f"{result.path_length:.2f} m ({stretch:.2f}×)" if result.success else "N/A"),
            ("Total LQR-RRT* Cost", f"{result.total_cost:.2f}" if result.success else "N/A"),
            ("Min Clearance", f"{min_clr:.2f} m (≥ {margin:.2f} m)" if result.success else "N/A"),
            ("LQR Gain Cache Hit", f"{hit_pct:.1f}% ({result.gain_cache_misses} solves)"),
            ("Planning Runtime", f"{result.elapsed_seconds:.3f} s"),
        ]
        if mpc_result is not None:
            kpi_rows.append(
                ("MPC Mean / Max Err", f"{mpc_result.mean_tracking_error:.3f} / {mpc_result.max_tracking_error:.3f} m")
            )

        _render_kpi_card(
            ax_kpi,
            th,
            status_ok=result.success,
            status_text="SAFE · OPTIMAL" if result.success else "NO PATH",
            rows=kpi_rows,
        )

        # 2. Cost Convergence Panel
        _style_axis(ax_conv, th)
        ax_conv.set_title(
            "Asymptotic Cost Convergence",
            fontsize=9.5,
            fontweight="bold",
            loc="left",
            pad=6,
            color=th.text_primary,
        )
        ax_conv.set_xlabel("Iteration", fontsize=8.5)
        ax_conv.set_ylabel("Path Length / Cost", fontsize=8.5)
        if result.cost_history:
            iters = [pt[0] for pt in result.cost_history]
            lens = [pt[1] for pt in result.cost_history]
            costs = [pt[2] for pt in result.cost_history]
            ax_conv.plot(iters, costs, color=th.u0_color, linewidth=1.8, label="Total cost")
            ax_conv.plot(iters, lens, color=th.path_color, linewidth=1.8, linestyle="--", label="Path length [m]")
            ax_conv.fill_between(iters, lens, costs, color=th.u0_color, alpha=0.08)
            ax_conv.axhline(straight, color=th.text_muted, linestyle=":", linewidth=1.0, label=f"Lower bound ({straight:.1f} m)")
            c_leg = ax_conv.legend(
                loc="upper right", fontsize=7.5, frameon=True, facecolor=th.card_bg, edgecolor=th.card_border
            )
            for txt in c_leg.get_texts():
                txt.set_color(th.text_secondary)
        else:
            ax_conv.text(0.5, 0.5, "No convergence data", ha="center", va="center", color=th.text_muted, transform=ax_conv.transAxes)

        # 3-5. Bottom Telemetry Strip (Clearance, Speed, Controls)
        if result.success and result.trajectory.shape[0] > 1:
            times, clearances, speeds, _ = _compute_trajectory_telemetry(
                env, result.trajectory, result.controls, planner.config.lqr.dt, planner.config.system_type
            )
            u_times = times[:-1]

            # Obstacle Clearance
            _style_axis(ax_clr, th)
            ax_clr.set_title(
                "CBF Safety Clearance",
                fontsize=9.5,
                fontweight="bold",
                loc="left",
                pad=6,
                color=th.text_primary,
            )
            ax_clr.plot(times, clearances, color=th.clearance_color, linewidth=1.9, label="Min clearance")
            ax_clr.axhline(margin, color=th.safety_line_color, linestyle="--", linewidth=1.2, label=f"Safety margin ({margin:.2f} m)")
            ax_clr.fill_between(times, margin, clearances, where=(clearances >= margin), color=th.clearance_color, alpha=0.14)
            ax_clr.set_xlabel("Time [s]", fontsize=8.5)
            ax_clr.set_ylabel("Clearance [m]", fontsize=8.5)
            ax_clr.set_ylim(bottom=0.0)
            l1 = ax_clr.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor=th.card_bg, edgecolor=th.card_border)
            for txt in l1.get_texts():
                txt.set_color(th.text_secondary)

            # Speed Profile
            _style_axis(ax_spd, th)
            ax_spd.set_title(
                "Execution Speed Profile",
                fontsize=9.5,
                fontweight="bold",
                loc="left",
                pad=6,
                color=th.text_primary,
            )
            ax_spd.plot(times, speeds, color=th.speed_color, linewidth=1.9, label="Speed |v(t)|")
            ax_spd.fill_between(times, 0.0, speeds, color=th.speed_color, alpha=0.14)
            ax_spd.set_xlabel("Time [s]", fontsize=8.5)
            ax_spd.set_ylabel("Speed [m/s]", fontsize=8.5)
            ax_spd.set_ylim(bottom=0.0)
            l2 = ax_spd.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor=th.card_bg, edgecolor=th.card_border)
            for txt in l2.get_texts():
                txt.set_color(th.text_secondary)

            # Control Inputs
            _style_axis(ax_ctrl, th)
            ax_ctrl.set_title(
                "LQR Control Effort",
                fontsize=9.5,
                fontweight="bold",
                loc="left",
                pad=6,
                color=th.text_primary,
            )
            lbl0, lbl1 = _control_labels(planner.config.system_type)
            if result.controls.shape[0] > 0:
                ax_ctrl.plot(u_times, result.controls[:, 0], color=th.u0_color, linewidth=1.5, label=lbl0)
                if result.controls.shape[1] > 1:
                    ax_ctrl.plot(u_times, result.controls[:, 1], color=th.u1_color, linewidth=1.5, alpha=0.9, label=lbl1)
                u_hi = float(np.max(planner.model.u_max))
                u_lo = float(np.min(planner.model.u_min))
                ax_ctrl.axhline(u_hi, color=th.text_muted, linestyle=":", linewidth=0.9)
                ax_ctrl.axhline(u_lo, color=th.text_muted, linestyle=":", linewidth=0.9)
            ax_ctrl.set_xlabel("Time [s]", fontsize=8.5)
            ax_ctrl.set_ylabel("Control", fontsize=8.5)
            l3 = ax_ctrl.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor=th.card_bg, edgecolor=th.card_border)
            for txt in l3.get_texts():
                txt.set_color(th.text_secondary)
        else:
            for ax_sub, lbl in (
                (ax_clr, "CBF Safety Clearance"),
                (ax_spd, "Execution Speed Profile"),
                (ax_ctrl, "LQR Control Effort"),
            ):
                _style_axis(ax_sub, th)
                ax_sub.set_title(lbl, fontsize=9.5, fontweight="bold", loc="left", pad=6, color=th.text_primary)
                ax_sub.text(0.5, 0.5, "No feasible trajectory", ha="center", va="center", color=th.text_muted, transform=ax_sub.transAxes)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, facecolor=fig.get_facecolor())

    if show:
        plt.show()

    return fig, ax_map


class LivePlanningVisualizer:
    """Real-time multi-panel dashboard & GIF recorder for LQR-CBF-RRT* planning.

    Attach ``visualizer.update`` directly to ``planner.plan(on_progress=visualizer.update)``.
    Uses in-place artist updates (``LineCollection``) for smooth, flicker-free rendering.
    """

    def __init__(
        self,
        planner: LQRCBFRRTStar,
        theme: str = "light",
        show_live: bool = False,
        record_frames: bool = False,
        pause_seconds: float = 0.01,
        dpi: int = 110,
    ) -> None:
        self.planner = planner
        self.theme = get_theme(theme)
        self.show_live = show_live
        self.record_frames = record_frames
        self.pause_seconds = pause_seconds
        self.dpi = dpi
        self.frames: List[Image.Image] = []
        self._kde_artists: List = []

        if self.show_live:
            plt.ion()

        self.fig = plt.figure(figsize=(13.6, 7.2), facecolor=self.theme.figure_bg)
        gs = GridSpec(
            2,
            2,
            figure=self.fig,
            width_ratios=[2.15, 1.0],
            height_ratios=[1.15, 1.0],
            hspace=0.34,
            wspace=0.22,
            left=0.055,
            right=0.97,
            top=0.885,
            bottom=0.085,
        )
        self.ax_map = self.fig.add_subplot(gs[:, 0])
        self.ax_kpi = self.fig.add_subplot(gs[0, 1])
        self.ax_conv = self.fig.add_subplot(gs[1, 1])

        model_label = planner.config.system_type.value.replace("_", " ").title()
        self.fig.suptitle(
            f"LQR-CBF-RRT* Live Planning  ·  {model_label}",
            x=0.055,
            y=0.96,
            ha="left",
            fontsize=13.5,
            fontweight="bold",
            color=self.theme.text_primary,
        )
        mode_str = "CEM-KDE Adaptive Sampling" if planner.config.adaptive_sampling.enabled else "Uniform Goal-Biased Sampling"
        self.fig.text(0.055, 0.918, f"QP-Free CBF Verification  |  {mode_str}", fontsize=9.2, color=self.theme.text_muted)

        # Static workspace layer
        _draw_environment(self.ax_map, planner.env, planner.config.cbf.safety_margin, self.theme)
        _draw_endpoints(
            self.ax_map,
            (float(planner.start_state[0]), float(planner.start_state[1])),
            (float(planner.goal_state[0]), float(planner.goal_state[1])),
            planner.config.goal_radius,
            self.theme,
        )

        # Dynamic tree & incumbent best path artists
        self._tree_lc = LineCollection(
            [],
            colors=self.theme.tree_color,
            linewidths=0.8,
            alpha=self.theme.tree_alpha,
            zorder=1.3,
            label="RRT* tree",
        )
        self.ax_map.add_collection(self._tree_lc)

        (self._best_glow,) = self.ax_map.plot(
            [], [], color=self.theme.path_glow, linewidth=6.0, alpha=0.3, solid_capstyle="round", zorder=5
        )
        (self._best_line,) = self.ax_map.plot(
            [], [], color=self.theme.path_color, linewidth=2.5, solid_capstyle="round", label="Best safe path", zorder=6
        )

        leg = self.ax_map.legend(
            loc="upper left", fontsize=8.0, frameon=True, facecolor=self.theme.card_bg, edgecolor=self.theme.card_border, ncol=2
        )
        for txt in leg.get_texts():
            txt.set_color(self.theme.text_secondary)

        # Convergence axis setup
        _style_axis(self.ax_conv, self.theme)
        self.ax_conv.set_title(
            "Cost Convergence",
            fontsize=9.5,
            fontweight="bold",
            loc="left",
            pad=6,
            color=self.theme.text_primary,
        )
        self.ax_conv.set_xlabel("Iteration", fontsize=8.5)
        self.ax_conv.set_ylabel("Path Length / Cost", fontsize=8.5)
        self.ax_conv.set_xlim(0, planner.config.max_iter)
        self._straight_dist = math.hypot(
            float(planner.goal_state[0] - planner.start_state[0]),
            float(planner.goal_state[1] - planner.start_state[1]),
        )
        self.ax_conv.axhline(
            self._straight_dist, color=self.theme.text_muted, linestyle=":", linewidth=1.0, label="Straight-line bound"
        )
        (self._conv_cost_line,) = self.ax_conv.plot([], [], color=self.theme.u0_color, linewidth=1.8, label="Total cost")
        (self._conv_len_line,) = self.ax_conv.plot(
            [], [], color=self.theme.path_color, linewidth=1.8, linestyle="--", label="Path length"
        )
        c_leg = self.ax_conv.legend(
            loc="upper right", fontsize=7.5, frameon=True, facecolor=self.theme.card_bg, edgecolor=self.theme.card_border
        )
        for txt in c_leg.get_texts():
            txt.set_color(self.theme.text_secondary)

    def update(self, snapshot: PlanningSnapshot) -> None:
        """Update dashboard artists from a ``PlanningSnapshot``."""
        # Update RRT* tree segments in-place
        if snapshot.edge_segments.shape[0] > 0:
            self._tree_lc.set_segments(snapshot.edge_segments)

        # Update KDE contours if present
        if snapshot.kde_grid is not None:
            for art in self._kde_artists:
                art.remove()
            self._kde_artists.clear()
            xx, yy, density = snapshot.kde_grid
            d_max = float(np.max(density))
            if d_max > 0.0:
                levels = np.linspace(0.08 * d_max, d_max, 10)
                cf = self.ax_map.contourf(
                    xx, yy, density, levels=levels, cmap=self.theme.kde_cmap, alpha=0.30, zorder=0.5
                )
                self._kde_artists.append(cf)

        # Update incumbent best path
        has_path = snapshot.best_trajectory is not None and snapshot.best_trajectory.shape[0] > 1
        if has_path and snapshot.best_trajectory is not None:
            xs = snapshot.best_trajectory[:, 0]
            ys = snapshot.best_trajectory[:, 1]
            self._best_glow.set_data(xs, ys)
            self._best_line.set_data(xs, ys)
            min_clr = self.planner.env.min_clearance(snapshot.best_trajectory)
        else:
            min_clr = float("nan")

        # Update cost convergence curve
        if snapshot.cost_history:
            iters = [pt[0] for pt in snapshot.cost_history]
            lens = [pt[1] for pt in snapshot.cost_history]
            costs = [pt[2] for pt in snapshot.cost_history]
            self._conv_cost_line.set_data(iters, costs)
            self._conv_len_line.set_data(iters, lens)
            y_hi = max(max(costs), self._straight_dist * 1.15) * 1.08
            y_lo = self._straight_dist * 0.90
            self.ax_conv.set_ylim(y_lo, y_hi)

        # Update KPI telemetry card
        total_cache = snapshot.gain_cache_hits + snapshot.gain_cache_misses
        hit_pct = 100.0 * snapshot.gain_cache_hits / total_cache if total_cache > 0 else 0.0
        progress = snapshot.iteration / float(max(1, snapshot.max_iter))
        status_text = (
            "CONVERGED"
            if (has_path and snapshot.iteration >= snapshot.max_iter)
            else ("OPTIMIZING" if has_path else "EXPLORING")
        )
        rows = [
            ("Iteration", f"{snapshot.iteration:,} / {snapshot.max_iter:,} ({100.0 * progress:4.0f}%)"),
            ("Tree Nodes", f"{snapshot.tree_size:,}"),
            ("Best Path Length", f"{snapshot.best_path_length:.2f} m" if has_path else "Searching..."),
            ("Best Total Cost", f"{snapshot.best_cost:.2f}" if has_path else "—"),
            ("Min Clearance", f"{min_clr:.2f} m" if has_path else "—"),
            ("Gain Cache Hit", f"{hit_pct:.1f}%"),
            ("Elapsed Time", f"{snapshot.elapsed_seconds:.2f} s"),
        ]
        _render_kpi_card(
            self.ax_kpi,
            self.theme,
            status_ok=has_path,
            status_text=status_text,
            rows=rows,
            progress=progress,
        )

        self.fig.canvas.draw()
        if self.record_frames:
            self.frames.append(_capture_figure_rgb(self.fig, dpi=self.dpi))
        if self.show_live:
            plt.pause(self.pause_seconds)

    def save_gif(self, path: Union[str, Path], fps: int = 8, hold_last_frames: int = 10) -> Path:
        """Export recorded planning frames to a smooth looping GIF."""
        if not self.frames:
            raise RuntimeError("No frames recorded. Set record_frames=True before running plan().")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        all_frames = list(self.frames) + [self.frames[-1]] * max(0, hold_last_frames)
        duration_ms = int(round(1000.0 / max(1, fps)))
        all_frames[0].save(
            out,
            save_all=True,
            append_images=all_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
        return out

    def close(self) -> None:
        if self.show_live:
            plt.ioff()
        plt.close(self.fig)


def animate_execution(
    planner: LQRCBFRRTStar,
    result: PlanResult,
    mpc_result: Optional[MPCTrackResult] = None,
    save_gif_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    theme: str = "light",
    fps: int = 20,
    max_frames: int = 90,
    dpi: int = 110,
) -> Optional[Path]:
    """Animate robot execution along the planned or MPC-tracked trajectory with live telemetry.

    Displays an oriented robot chassis with its CBF safety envelope, traversed trail,
    live MPC receding-horizon lookahead arc (if ``mpc_result`` is given), and synchronized
    clearance, speed, and control telemetry plots.
    """
    if not result.success or result.trajectory.shape[0] < 2:
        raise ValueError("Cannot animate execution for an unsuccessful or empty plan.")

    th = get_theme(theme)
    env = planner.env
    margin = planner.config.cbf.safety_margin

    if mpc_result is not None and mpc_result.states.shape[0] >= 2:
        exec_states = mpc_result.states
        exec_controls = mpc_result.controls
        exec_dt = mpc_result.dt
        exec_sys: Optional[SystemType] = None
        exec_label = "MPC Closed-Loop Execution"
        horizons = mpc_result.predicted_horizons
    else:
        exec_states = result.trajectory
        exec_controls = result.controls
        exec_dt = planner.config.lqr.dt
        exec_sys = planner.config.system_type
        exec_label = f"LQR-CBF Execution ({planner.config.system_type.value.replace('_', ' ').title()})"
        horizons = None

    times, clearances, speeds, headings = _compute_trajectory_telemetry(
        env, exec_states, exec_controls, exec_dt, exec_sys
    )
    n_steps = exec_states.shape[0]
    frame_indices = np.unique(np.linspace(0, n_steps - 1, min(max_frames, n_steps), dtype=int))

    if show:
        plt.ion()

    fig = plt.figure(figsize=(14.0, 7.6), facecolor=th.figure_bg)
    gs = GridSpec(
        3,
        2,
        figure=fig,
        width_ratios=[2.05, 1.0],
        hspace=0.42,
        wspace=0.24,
        left=0.055,
        right=0.97,
        top=0.885,
        bottom=0.08,
    )
    ax_map = fig.add_subplot(gs[:, 0])
    ax_clr = fig.add_subplot(gs[0, 1])
    ax_spd = fig.add_subplot(gs[1, 1])
    ax_ctrl = fig.add_subplot(gs[2, 1])

    fig.suptitle(
        f"LQR-CBF-RRT* Execution Telemetry  ·  {exec_label}",
        x=0.055,
        y=0.96,
        ha="left",
        fontsize=13.5,
        fontweight="bold",
        color=th.text_primary,
    )
    fig.text(
        0.055,
        0.918,
        f"Total Duration: {times[-1]:.2f} s  |  Path Length: {result.path_length:.2f} m  |  Safety Margin: {margin:.2f} m",
        fontsize=9.2,
        color=th.text_muted,
    )

    # Workspace static layer + planned reference path
    _draw_environment(ax_map, env, margin, th)
    ax_map.plot(
        result.trajectory[:, 0],
        result.trajectory[:, 1],
        color=th.text_muted,
        linestyle="--",
        linewidth=1.4,
        alpha=0.65,
        label="Reference path",
        zorder=4,
    )
    _draw_endpoints(
        ax_map,
        (float(planner.start_state[0]), float(planner.start_state[1])),
        (float(planner.goal_state[0]), float(planner.goal_state[1])),
        planner.config.goal_radius,
        th,
    )

    # Dynamic execution artists
    (trail_glow,) = ax_map.plot([], [], color=th.path_glow, linewidth=6.0, alpha=0.30, solid_capstyle="round", zorder=5)
    (trail_line,) = ax_map.plot([], [], color=th.path_color, linewidth=2.5, solid_capstyle="round", label="Executed trail", zorder=6)
    (horizon_line,) = ax_map.plot(
        [], [], color=th.horizon_color, linewidth=2.4, linestyle="-", label="MPC horizon" if horizons is not None else None, zorder=7.5
    )

    # Robot chassis polygon + circular safety envelope
    envelope_r = max(0.35, margin)
    robot_env_circle = patches.Circle(
        (exec_states[0, 0], exec_states[0, 1]),
        envelope_r,
        edgecolor=th.robot_fill,
        facecolor=th.robot_fill,
        alpha=0.18,
        linewidth=1.3,
        linestyle="-",
        zorder=8,
    )
    ax_map.add_patch(robot_env_circle)
    robot_poly = patches.Polygon(
        _robot_polygon(float(exec_states[0, 0]), float(exec_states[0, 1]), float(headings[0])),
        closed=True,
        facecolor=th.robot_fill,
        edgecolor=th.robot_edge,
        linewidth=1.5,
        zorder=10,
    )
    ax_map.add_patch(robot_poly)

    # Corner HUD pill (bottom-right to stay clear of start/goal and obstacles)
    hud_text = ax_map.text(
        0.98,
        0.03,
        "",
        transform=ax_map.transAxes,
        fontsize=8.5,
        family="monospace",
        fontweight="bold",
        color=th.text_primary,
        va="bottom",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.45", facecolor=th.card_bg, edgecolor=th.card_border, alpha=0.94),
        zorder=11,
    )

    leg = ax_map.legend(
        loc="upper left", fontsize=8.0, frameon=True, facecolor=th.card_bg, edgecolor=th.card_border, ncol=2
    )
    for txt in leg.get_texts():
        txt.set_color(th.text_secondary)

    # Telemetry right strip plots (static full curves + moving playhead)
    _style_axis(ax_clr, th)
    ax_clr.set_title("Obstacle Clearance", fontsize=9.2, fontweight="bold", loc="left", pad=5, color=th.text_primary)
    ax_clr.plot(times, clearances, color=th.clearance_color, linewidth=1.6, alpha=0.85)
    ax_clr.axhline(margin, color=th.safety_line_color, linestyle="--", linewidth=1.1)
    ax_clr.fill_between(times, margin, clearances, where=(clearances >= margin), color=th.clearance_color, alpha=0.12)
    ax_clr.set_ylabel("Clearance [m]", fontsize=8.2)
    ax_clr.set_ylim(bottom=0.0)
    clr_vline = ax_clr.axvline(0.0, color=th.text_secondary, linewidth=1.0, linestyle=":")
    (clr_dot,) = ax_clr.plot([0.0], [clearances[0]], "o", color=th.clearance_color, markersize=5.5, zorder=6)

    _style_axis(ax_spd, th)
    ax_spd.set_title("Speed Profile", fontsize=9.2, fontweight="bold", loc="left", pad=5, color=th.text_primary)
    ax_spd.plot(times, speeds, color=th.speed_color, linewidth=1.6, alpha=0.85)
    ax_spd.fill_between(times, 0.0, speeds, color=th.speed_color, alpha=0.12)
    ax_spd.set_ylabel("Speed [m/s]", fontsize=8.2)
    ax_spd.set_ylim(bottom=0.0)
    spd_vline = ax_spd.axvline(0.0, color=th.text_secondary, linewidth=1.0, linestyle=":")
    (spd_dot,) = ax_spd.plot([0.0], [speeds[0]], "o", color=th.speed_color, markersize=5.5, zorder=6)

    _style_axis(ax_ctrl, th)
    ax_ctrl.set_title("Control Commands", fontsize=9.2, fontweight="bold", loc="left", pad=5, color=th.text_primary)
    u_times = times[: exec_controls.shape[0]]
    lbl0, lbl1 = _control_labels(exec_sys)
    if exec_controls.shape[0] > 0:
        ax_ctrl.plot(u_times, exec_controls[:, 0], color=th.u0_color, linewidth=1.4, label=lbl0)
        if exec_controls.shape[1] > 1:
            ax_ctrl.plot(u_times, exec_controls[:, 1], color=th.u1_color, linewidth=1.4, label=lbl1)
        c_leg = ax_ctrl.legend(
            loc="upper right", fontsize=7.3, frameon=True, facecolor=th.card_bg, edgecolor=th.card_border
        )
        for txt in c_leg.get_texts():
            txt.set_color(th.text_secondary)
    ax_ctrl.set_xlabel("Time [s]", fontsize=8.2)
    ax_ctrl.set_ylabel("Control", fontsize=8.2)
    ctrl_vline = ax_ctrl.axvline(0.0, color=th.text_secondary, linewidth=1.0, linestyle=":")

    frames: List[Image.Image] = []
    for idx in frame_indices:
        i = int(idx)
        t_now = float(times[i])
        x_now, y_now = float(exec_states[i, 0]), float(exec_states[i, 1])
        th_now = float(headings[i])

        trail_glow.set_data(exec_states[: i + 1, 0], exec_states[: i + 1, 1])
        trail_line.set_data(exec_states[: i + 1, 0], exec_states[: i + 1, 1])
        robot_env_circle.center = (x_now, y_now)
        robot_poly.set_xy(_robot_polygon(x_now, y_now, th_now))

        if horizons is not None and i < horizons.shape[0]:
            horizon_line.set_data(horizons[i, :, 0], horizons[i, :, 1])
        else:
            horizon_line.set_data([], [])

        clr_vline.set_xdata([t_now, t_now])
        clr_dot.set_data([t_now], [float(clearances[i])])
        spd_vline.set_xdata([t_now, t_now])
        spd_dot.set_data([t_now], [float(speeds[i])])
        ctrl_vline.set_xdata([t_now, t_now])

        hud_text.set_text(
            f"t = {t_now:5.2f} s  |  speed = {speeds[i]:4.2f} m/s  |  clearance = {clearances[i]:4.2f} m"
        )

        fig.canvas.draw()
        if save_gif_path is not None:
            frames.append(_capture_figure_rgb(fig, dpi=dpi))
        if show:
            plt.pause(1.0 / max(1, fps))

    out_path: Optional[Path] = None
    if save_gif_path is not None and frames:
        out_path = Path(save_gif_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        all_frames = frames + [frames[-1]] * 12
        duration_ms = int(round(1000.0 / max(1, fps)))
        all_frames[0].save(
            out_path,
            save_all=True,
            append_images=all_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )

    if show:
        plt.ioff()
        plt.show()
    else:
        plt.close(fig)

    return out_path
