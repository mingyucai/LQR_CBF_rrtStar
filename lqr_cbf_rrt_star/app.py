"""Interactive macOS / Desktop Studio application for LQR-CBF-RRT* motion planning."""

from __future__ import annotations

from dataclasses import replace
import math
import sys
import threading
import time
from typing import List, Optional, Tuple

import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
import matplotlib.patches as patches
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from lqr_cbf_rrt_star.config import (
    AdaptiveSamplingConfig,
    CBFConfig,
    CircleObstacle,
    PlannerConfig,
    PlanningSnapshot,
    PlanResult,
    SystemType,
)
from lqr_cbf_rrt_star.env import Environment
from lqr_cbf_rrt_star.factory import PlannerFactory
from lqr_cbf_rrt_star.mpc_tracker import MPCTracker, MPCTrackResult
from lqr_cbf_rrt_star.plotting import (
    DARK_THEME,
    LIGHT_THEME,
    PlotTheme,
    _compute_trajectory_telemetry,
    _control_labels,
    _draw_endpoints,
    _draw_environment,
    _robot_polygon,
    _style_axis,
    get_theme,
    plot_plan,
)
from lqr_cbf_rrt_star.rrt_star import LQRCBFRRTStar

MODEL_DISPLAY_NAMES = [
    ("Single Integrator  [x, y]", SystemType.SINGLE_INTEGRATOR),
    ("Double Integrator  [x, y, vx, vy]", SystemType.DOUBLE_INTEGRATOR),
    ("Unicycle Velocity  [x, y, θ]", SystemType.UNICYCLE_VELOCITY),
    ("Unicycle Acceleration  [x, y, v, θ]", SystemType.UNICYCLE_ACCELERATION),
]


def _build_qss(theme: PlotTheme) -> str:
    """Build a crisp, modern macOS-native Qt stylesheet matching ``PlotTheme``."""
    is_dark = theme.name == "dark"
    input_bg = "#0F172A" if is_dark else "#F8FAFC"
    hover_bg = "#1E293B" if is_dark else "#EFF6FF"
    btn_bg = "#1E293B" if is_dark else "#F1F5F9"
    btn_checked = theme.path_color
    btn_checked_fg = "#FFFFFF"
    primary_hover = "#0EA5E9" if is_dark else "#1D4ED8"
    danger_bg = "#DC2626"
    danger_hover = "#B91C1C"

    return f"""
    QMainWindow, QWidget {{
        background-color: {theme.figure_bg};
        color: {theme.text_primary};
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", sans-serif;
        font-size: 12px;
    }}
    QScrollArea {{
        border: none;
        background-color: {theme.figure_bg};
    }}
    QGroupBox {{
        background-color: {theme.card_bg};
        border: 1px solid {theme.card_border};
        border-radius: 10px;
        margin-top: 12px;
        padding: 12px 10px 10px 10px;
        font-weight: bold;
        color: {theme.text_secondary};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 12px;
        padding: 0 6px;
        color: {theme.text_muted};
        font-size: 10px;
        letter-spacing: 0.6px;
        text-transform: uppercase;
    }}
    QLabel {{
        background-color: transparent;
        color: {theme.text_secondary};
    }}
    QComboBox, QSpinBox, QDoubleSpinBox {{
        background-color: {input_bg};
        color: {theme.text_primary};
        border: 1px solid {theme.card_border};
        border-radius: 6px;
        padding: 4px 8px;
        min-height: 22px;
    }}
    QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 1px solid {theme.path_color};
    }}
    QPushButton {{
        background-color: {btn_bg};
        color: {theme.text_primary};
        border: 1px solid {theme.card_border};
        border-radius: 7px;
        padding: 6px 10px;
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: {hover_bg};
        border-color: {theme.path_color};
    }}
    QPushButton:checked {{
        background-color: {btn_checked};
        color: {btn_checked_fg};
        border-color: {btn_checked};
    }}
    QPushButton:disabled {{
        opacity: 0.45;
        color: {theme.text_muted};
    }}
    QPushButton#PrimaryBtn {{
        background-color: {theme.path_color};
        color: #FFFFFF;
        border: none;
        padding: 9px 14px;
        font-size: 13px;
        font-weight: bold;
        border-radius: 8px;
    }}
    QPushButton#PrimaryBtn:hover {{
        background-color: {primary_hover};
    }}
    QPushButton#StopBtn {{
        background-color: {danger_bg};
        color: #FFFFFF;
        border: none;
        padding: 9px 14px;
        font-size: 13px;
        font-weight: bold;
        border-radius: 8px;
    }}
    QPushButton#StopBtn:hover {{
        background-color: {danger_hover};
    }}
    QCheckBox {{
        spacing: 7px;
        color: {theme.text_secondary};
        background-color: transparent;
    }}
    QProgressBar {{
        background-color: {theme.grid_color};
        border: none;
        border-radius: 4px;
        height: 7px;
        text-align: center;
    }}
    QProgressBar::chunk {{
        background-color: {theme.path_color};
        border-radius: 4px;
    }}
    QFrame#KpiBar {{
        background-color: {theme.card_bg};
        border: 1px solid {theme.card_border};
        border-radius: 10px;
    }}
    QSplitter::handle {{
        background-color: {theme.card_border};
        width: 1px;
        height: 1px;
    }}
    """


class PlanningWorker(QThread):
    """Background worker thread running LQR-CBF-RRT* + optional MPC tracking."""

    progress_signal = Signal(object)  # PlanningSnapshot
    finished_signal = Signal(object, object, object)  # (planner, PlanResult, Optional[MPCTrackResult])
    error_signal = Signal(str)

    def __init__(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        env: Environment,
        config: PlannerConfig,
        run_mpc: bool,
        progress_interval: int = 20,
    ) -> None:
        super().__init__()
        self.start_xy = start
        self.goal_xy = goal
        self.env = env
        self.config = config
        self.run_mpc = run_mpc
        self.progress_interval = progress_interval
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            planner = PlannerFactory.create_planner(
                start=self.start_xy,
                goal=self.goal_xy,
                config=self.config,
                env=self.env,
            )

            def _emit_and_yield(snap: PlanningSnapshot) -> None:
                self.progress_signal.emit(snap)
                # Give the Qt main thread time to paint the frame before next heavy batch
                time.sleep(0.025)

            result = planner.plan(
                on_progress=_emit_and_yield,
                progress_interval=self.progress_interval,
                cancel_check=self._cancel_event.is_set,
            )
            mpc_result: Optional[MPCTrackResult] = None
            if result.success and self.run_mpc and not self._cancel_event.is_set():
                mpc_result = MPCTracker().track(result.waypoints)
            self.finished_signal.emit(planner, result, mpc_result)
        except Exception as exc:
            self.error_signal.emit(str(exc))


class LQRCBFRRTStarApp(QMainWindow):
    """Production interactive desktop studio for LQR-CBF-RRT*."""

    def __init__(self, initial_theme: str = "dark") -> None:
        super().__init__()
        self.setWindowTitle("LQR-CBF-RRT* Motion Planning Studio")
        self.resize(1440, 880)
        self.setMinimumSize(1120, 720)

        self.theme_name = initial_theme
        self.theme = get_theme(initial_theme)

        # Mutable interactive scene state
        self.x_range: Tuple[float, float] = (0.0, 50.0)
        self.y_range: Tuple[float, float] = (0.0, 30.0)
        self.start_xy: Tuple[float, float] = (2.0, 2.0)
        self.goal_xy: Tuple[float, float] = (30.0, 24.0)
        self.obstacles: List[CircleObstacle] = list(Environment.default().circle_obstacles)
        self.selected_obs_idx: Optional[int] = None
        self.interaction_mode: str = "select"  # select | start | goal | add_obs | del_obs
        self._drag_target: Optional[Tuple[str, int]] = None

        # Planning & execution state
        self.worker: Optional[PlanningWorker] = None
        self.last_planner: Optional[LQRCBFRRTStar] = None
        self.last_result: Optional[PlanResult] = None
        self.last_mpc: Optional[MPCTrackResult] = None
        self.last_snapshot: Optional[PlanningSnapshot] = None

        # Execution playback state
        self._exec_states: Optional[np.ndarray] = None
        self._exec_controls: Optional[np.ndarray] = None
        self._exec_times: Optional[np.ndarray] = None
        self._exec_clearances: Optional[np.ndarray] = None
        self._exec_speeds: Optional[np.ndarray] = None
        self._exec_headings: Optional[np.ndarray] = None
        self._exec_horizons: Optional[np.ndarray] = None
        self._exec_idx: int = 0
        self._is_playing: bool = False
        self._playback_speed: float = 1.0

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(33)  # ~30 FPS
        self._play_timer.timeout.connect(self._advance_playback)

        self._build_ui()
        self._apply_theme()
        self._apply_model_preset(SystemType.DOUBLE_INTEGRATOR)
        self._redraw_workspace()
        self._redraw_telemetry_empty()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(10)

        splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(splitter)

        # Left scrollable control sidebar
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sidebar_scroll.setMinimumWidth(335)
        sidebar_scroll.setMaximumWidth(400)

        sidebar_inner = QWidget()
        sb = QVBoxLayout(sidebar_inner)
        sb.setContentsMargins(4, 2, 8, 8)
        sb.setSpacing(8)

        # Top branding + theme toggle
        hdr = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        self.lbl_app_title = QLabel("LQR-CBF-RRT* Studio")
        title_font = QFont()
        title_font.setPointSize(15)
        title_font.setBold(True)
        self.lbl_app_title.setFont(title_font)
        self.lbl_app_sub = QLabel("Safe & Optimal Kinodynamic Planner")
        self.lbl_app_sub.setStyleSheet("font-size: 11px;")
        title_col.addWidget(self.lbl_app_title)
        title_col.addWidget(self.lbl_app_sub)
        hdr.addLayout(title_col, 1)

        self.btn_theme = QPushButton("Light" if self.theme_name == "dark" else "Dark")
        self.btn_theme.setFixedWidth(64)
        self.btn_theme.clicked.connect(self._toggle_theme)
        hdr.addWidget(self.btn_theme)
        sb.addLayout(hdr)

        # --- Group 1: Interactive Map Editor ---
        grp_editor = QGroupBox("Workspace Editor")
        ed_lay = QVBoxLayout(grp_editor)
        ed_lay.setSpacing(6)

        mode_grid = QGridLayout()
        mode_grid.setSpacing(5)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        mode_defs = [
            ("Select / Drag", "select", 0, 0),
            ("Add Obstacle", "add_obs", 0, 1),
            ("Set Start", "start", 1, 0),
            ("Set Goal", "goal", 1, 1),
            ("Delete Obstacle", "del_obs", 2, 0),
        ]
        self._mode_buttons = {}
        for label, key, r, c in mode_defs:
            btn = QPushButton(label)
            btn.setCheckable(True)
            if key == "select":
                btn.setChecked(True)
            btn.clicked.connect(lambda checked, k=key: self._set_mode(k))
            self.mode_group.addButton(btn)
            self._mode_buttons[key] = btn
            mode_grid.addWidget(btn, r, c)

        btn_clear_obs = QPushButton("Clear Obstacles")
        btn_clear_obs.clicked.connect(self._clear_obstacles)
        mode_grid.addWidget(btn_clear_obs, 2, 1)
        ed_lay.addLayout(mode_grid)

        # Obstacle radius slider + spinbox
        rad_row = QHBoxLayout()
        rad_row.addWidget(QLabel("Obstacle Radius [m]"))
        self.spin_obs_radius = QDoubleSpinBox()
        self.spin_obs_radius.setRange(0.5, 8.0)
        self.spin_obs_radius.setSingleStep(0.25)
        self.spin_obs_radius.setValue(2.5)
        self.spin_obs_radius.valueChanged.connect(self._on_radius_spin_changed)
        rad_row.addWidget(self.spin_obs_radius)
        ed_lay.addLayout(rad_row)

        self.slider_obs_radius = QSlider(Qt.Horizontal)
        self.slider_obs_radius.setRange(5, 80)  # 0.5 .. 8.0
        self.slider_obs_radius.setValue(25)
        self.slider_obs_radius.valueChanged.connect(self._on_radius_slider_changed)
        ed_lay.addWidget(self.slider_obs_radius)

        # Quick map presets
        preset_row = QHBoxLayout()
        btn_default_map = QPushButton("Default Map")
        btn_default_map.clicked.connect(self._load_default_map)
        btn_dense_map = QPushButton("Dense Map")
        btn_dense_map.clicked.connect(self._load_dense_map)
        preset_row.addWidget(btn_default_map)
        preset_row.addWidget(btn_dense_map)
        ed_lay.addLayout(preset_row)

        self.lbl_editor_hint = QLabel(
            "Tip: Drag Start, Goal, or obstacles. Right-click or scroll on an obstacle to delete/resize."
        )
        self.lbl_editor_hint.setWordWrap(True)
        self.lbl_editor_hint.setStyleSheet("font-size: 10.5px;")
        ed_lay.addWidget(self.lbl_editor_hint)
        sb.addWidget(grp_editor)

        # --- Group 2: Dynamical Model ---
        grp_model = QGroupBox("Dynamical System")
        m_lay = QVBoxLayout(grp_model)
        m_lay.setSpacing(6)
        self.combo_model = QComboBox()
        for disp, st in MODEL_DISPLAY_NAMES:
            self.combo_model.addItem(disp, st)
        self.combo_model.setCurrentIndex(1)  # Double Integrator default
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)
        m_lay.addWidget(self.combo_model)
        sb.addWidget(grp_model)

        # --- Group 3: Planner & CBF Parameters ---
        grp_params = QGroupBox("Planner, LQR & CBF Parameters")
        p_grid = QGridLayout(grp_params)
        p_grid.setSpacing(6)

        self.spin_max_iter = QSpinBox()
        self.spin_max_iter.setRange(50, 4000)
        self.spin_max_iter.setSingleStep(50)
        self.spin_max_iter.setValue(600)

        self.spin_step_len = QDoubleSpinBox()
        self.spin_step_len.setRange(1.0, 15.0)
        self.spin_step_len.setSingleStep(0.5)
        self.spin_step_len.setValue(6.0)

        self.spin_search_r = QDoubleSpinBox()
        self.spin_search_r.setRange(10.0, 90.0)
        self.spin_search_r.setSingleStep(5.0)
        self.spin_search_r.setValue(45.0)

        self.spin_goal_rate = QDoubleSpinBox()
        self.spin_goal_rate.setRange(0.01, 0.50)
        self.spin_goal_rate.setSingleStep(0.02)
        self.spin_goal_rate.setValue(0.10)

        self.spin_alpha1 = QDoubleSpinBox()
        self.spin_alpha1.setRange(0.5, 10.0)
        self.spin_alpha1.setSingleStep(0.25)
        self.spin_alpha1.setValue(3.0)

        self.spin_alpha2 = QDoubleSpinBox()
        self.spin_alpha2.setRange(0.5, 10.0)
        self.spin_alpha2.setSingleStep(0.25)
        self.spin_alpha2.setValue(3.0)

        self.spin_margin = QDoubleSpinBox()
        self.spin_margin.setRange(0.0, 2.5)
        self.spin_margin.setSingleStep(0.1)
        self.spin_margin.setValue(0.50)
        self.spin_margin.valueChanged.connect(lambda _: self._redraw_workspace())

        self.chk_fixed_seed = QCheckBox("Fixed Seed")
        self.chk_fixed_seed.setChecked(True)
        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(0, 99999)
        self.spin_seed.setValue(42)
        self.chk_fixed_seed.toggled.connect(self.spin_seed.setEnabled)

        param_rows = [
            ("Max Iterations", self.spin_max_iter),
            ("Step Length [m]", self.spin_step_len),
            ("Search Radius γ", self.spin_search_r),
            ("Goal Bias Rate", self.spin_goal_rate),
            ("CBF Gain α₁", self.spin_alpha1),
            ("HOCBF Gain α₂", self.spin_alpha2),
            ("Safety Margin [m]", self.spin_margin),
        ]
        for row_i, (lbl, widget) in enumerate(param_rows):
            p_grid.addWidget(QLabel(lbl), row_i, 0)
            p_grid.addWidget(widget, row_i, 1)

        p_grid.addWidget(self.chk_fixed_seed, len(param_rows), 0)
        p_grid.addWidget(self.spin_seed, len(param_rows), 1)
        sb.addWidget(grp_params)

        # --- Group 4: Algorithmic & Display Options ---
        grp_opts = QGroupBox("Algorithm & Display")
        o_lay = QVBoxLayout(grp_opts)
        o_lay.setSpacing(5)
        self.chk_adaptive = QCheckBox("CEM-KDE Adaptive Sampling")
        self.chk_adaptive.setChecked(True)
        self.chk_solve_qp = QCheckBox("CBF-QP Safety Filter (SLSQP)")
        self.chk_solve_qp.setChecked(False)
        self.chk_mpc = QCheckBox("MPC Closed-Loop Tracking")
        self.chk_mpc.setChecked(True)
        self.chk_show_tree = QCheckBox("Show RRT* Search Tree")
        self.chk_show_tree.setChecked(True)
        self.chk_show_tree.toggled.connect(lambda _: self._redraw_workspace())
        self.chk_show_kde = QCheckBox("Show CEM-KDE Density")
        self.chk_show_kde.setChecked(True)
        self.chk_show_kde.toggled.connect(lambda _: self._redraw_workspace())

        for chk in (
            self.chk_adaptive,
            self.chk_solve_qp,
            self.chk_mpc,
            self.chk_show_tree,
            self.chk_show_kde,
        ):
            o_lay.addWidget(chk)
        sb.addWidget(grp_opts)

        # --- Primary Actions ---
        act_row = QHBoxLayout()
        self.btn_run = QPushButton("Run Planner")
        self.btn_run.setObjectName("PrimaryBtn")
        self.btn_run.clicked.connect(self._start_planning)

        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setObjectName("StopBtn")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_planning)

        act_row.addWidget(self.btn_run, 2)
        act_row.addWidget(self.btn_stop, 1)
        sb.addLayout(act_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        sb.addWidget(self.progress_bar)

        # --- Execution Playback Controls ---
        grp_exec = QGroupBox("Execution Playback")
        ex_lay = QVBoxLayout(grp_exec)
        ex_lay.setSpacing(6)

        pb_row = QHBoxLayout()
        self.btn_play = QPushButton("Play Execution")
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self._toggle_playback)

        self.combo_speed = QComboBox()
        self.combo_speed.addItems(["0.5×", "1×", "2×", "4×"])
        self.combo_speed.setCurrentIndex(1)
        self.combo_speed.setFixedWidth(68)
        self.combo_speed.currentIndexChanged.connect(self._on_speed_changed)

        self.btn_export = QPushButton("Export PNG")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_dashboard_png)

        pb_row.addWidget(self.btn_play, 2)
        pb_row.addWidget(self.combo_speed)
        pb_row.addWidget(self.btn_export, 1)
        ex_lay.addLayout(pb_row)

        self.slider_timeline = QSlider(Qt.Horizontal)
        self.slider_timeline.setRange(0, 0)
        self.slider_timeline.setEnabled(False)
        self.slider_timeline.valueChanged.connect(self._on_timeline_scrub)
        ex_lay.addWidget(self.slider_timeline)
        sb.addWidget(grp_exec)

        sb.addStretch(1)
        sidebar_scroll.setWidget(sidebar_inner)
        splitter.addWidget(sidebar_scroll)

        # ------------------------------------------------------------------
        # Right Main Studio Viewport
        # ------------------------------------------------------------------
        right_widget = QWidget()
        right_lay = QVBoxLayout(right_widget)
        right_lay.setContentsMargins(2, 0, 2, 0)
        right_lay.setSpacing(8)

        # Top KPI Telemetry Bar
        self.kpi_bar = QFrame()
        self.kpi_bar.setObjectName("KpiBar")
        kpi_lay = QHBoxLayout(self.kpi_bar)
        kpi_lay.setContentsMargins(14, 8, 14, 8)
        kpi_lay.setSpacing(18)

        self.lbl_status_badge = QLabel("  READY  ")
        self.lbl_status_badge.setStyleSheet("font-weight: bold; border-radius: 6px; padding: 3px 8px;")
        kpi_lay.addWidget(self.lbl_status_badge)

        self._kpi_labels = {}
        for key, title in [
            ("length", "Path Length"),
            ("cost", "Total Cost"),
            ("clearance", "Min Clearance"),
            ("nodes", "Tree Nodes"),
            ("cache", "Gain Cache"),
            ("elapsed", "Runtime"),
            ("mpc", "MPC Error"),
        ]:
            col = QVBoxLayout()
            col.setSpacing(1)
            k_title = QLabel(title)
            k_title.setStyleSheet("font-size: 10px;")
            k_val = QLabel("—")
            k_val.setStyleSheet('font-family: "SF Mono", Menlo, monospace; font-size: 12px; font-weight: bold;')
            col.addWidget(k_title)
            col.addWidget(k_val)
            kpi_lay.addLayout(col)
            self._kpi_labels[key] = (k_title, k_val)
        kpi_lay.addStretch(1)
        right_lay.addWidget(self.kpi_bar)

        # Main Workspace Canvas + Bottom Telemetry Canvas inside vertical splitter
        v_split = QSplitter(Qt.Vertical)
        right_lay.addWidget(v_split, 1)

        # Main Interactive Workspace Figure
        self.map_fig = Figure(figsize=(10, 5.8), dpi=100)
        self.map_ax = self.map_fig.add_subplot(111)
        self.map_fig.subplots_adjust(left=0.06, right=0.985, top=0.96, bottom=0.095)
        self.map_canvas = FigureCanvasQTAgg(self.map_fig)
        self.map_canvas.mpl_connect("button_press_event", self._on_canvas_press)
        self.map_canvas.mpl_connect("motion_notify_event", self._on_canvas_move)
        self.map_canvas.mpl_connect("button_release_event", self._on_canvas_release)
        self.map_canvas.mpl_connect("scroll_event", self._on_canvas_scroll)
        v_split.addWidget(self.map_canvas)

        # Bottom 3-panel Telemetry Strip Figure
        self.tel_fig = Figure(figsize=(10, 2.3), dpi=100)
        self.tel_axes = [
            self.tel_fig.add_subplot(1, 3, 1),
            self.tel_fig.add_subplot(1, 3, 2),
            self.tel_fig.add_subplot(1, 3, 3),
        ]
        self.tel_fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.22, wspace=0.24)
        self.tel_canvas = FigureCanvasQTAgg(self.tel_fig)
        v_split.addWidget(self.tel_canvas)
        v_split.setSizes([580, 220])

        splitter.addWidget(right_widget)
        splitter.setSizes([355, 1085])

        # Playback & live-planning overlay artists
        self._playhead_lines: List = []
        self._robot_poly: Optional[patches.Polygon] = None
        self._robot_env: Optional[patches.Circle] = None
        self._trail_glow = None
        self._trail_line = None
        self._horizon_line = None
        self._hud_text = None
        self._live_tree_lc: Optional[LineCollection] = None
        self._live_path_glow = None
        self._live_path_line = None
        self._live_kde_artists: List = []
        self._live_conv_cost = None
        self._live_conv_len = None
        self._live_nodes_txt = None
        self._live_cache_txt = None
        self._live_straight_dist: float = 1.0

    # ------------------------------------------------------------------
    # Theme & Presets
    # ------------------------------------------------------------------
    def _apply_theme(self) -> None:
        self.theme = get_theme(self.theme_name)
        self.setStyleSheet(_build_qss(self.theme))
        self.btn_theme.setText("Light" if self.theme_name == "dark" else "Dark")
        self.lbl_app_sub.setStyleSheet(f"font-size: 11px; color: {self.theme.text_muted};")
        self.lbl_editor_hint.setStyleSheet(f"font-size: 10.5px; color: {self.theme.text_muted};")
        for k_title, k_val in self._kpi_labels.values():
            k_title.setStyleSheet(f"font-size: 10px; color: {self.theme.text_muted};")
            k_val.setStyleSheet(
                f'font-family: "SF Mono", Menlo, monospace; font-size: 12px; '
                f'font-weight: bold; color: {self.theme.text_primary};'
            )
        self._set_status_badge("READY", ok=True)
        self.map_fig.set_facecolor(self.theme.figure_bg)
        self.tel_fig.set_facecolor(self.theme.figure_bg)

    def _toggle_theme(self) -> None:
        self.theme_name = "light" if self.theme_name == "dark" else "dark"
        self._apply_theme()
        self._redraw_workspace()
        if self.last_result is not None and self.last_result.success:
            self._redraw_telemetry_result()
            self._update_execution_frame(self._exec_idx)
        else:
            self._redraw_telemetry_empty()

    def _set_status_badge(self, text: str, ok: bool = True) -> None:
        bg = self.theme.badge_ok_bg if ok else self.theme.badge_fail_bg
        fg = self.theme.badge_ok_fg if ok else self.theme.badge_fail_fg
        self.lbl_status_badge.setText(f"  {text}  ")
        self.lbl_status_badge.setStyleSheet(
            f"background-color: {bg}; color: {fg}; font-weight: bold; "
            f"border-radius: 6px; padding: 4px 8px; font-size: 11px;"
        )

    def _current_system_type(self) -> SystemType:
        return self.combo_model.currentData()

    def _apply_model_preset(self, system_type: SystemType) -> None:
        cfg = PlannerConfig.tuned_for(system_type)
        self.spin_alpha1.setValue(cfg.cbf.alpha1)
        self.spin_alpha2.setValue(cfg.cbf.alpha2)
        self.spin_step_len.setValue(cfg.step_len)
        self.spin_search_r.setValue(cfg.search_radius)
        self.spin_goal_rate.setValue(cfg.goal_sample_rate)

    def _on_model_changed(self) -> None:
        self._apply_model_preset(self._current_system_type())

    # ------------------------------------------------------------------
    # Interactive Workspace Editing
    # ------------------------------------------------------------------
    def _set_mode(self, mode: str) -> None:
        self.interaction_mode = mode

    def _on_radius_slider_changed(self, val: int) -> None:
        r = val / 10.0
        if abs(self.spin_obs_radius.value() - r) > 1e-6:
            self.spin_obs_radius.blockSignals(True)
            self.spin_obs_radius.setValue(r)
            self.spin_obs_radius.blockSignals(False)
        self._resize_selected_obstacle(r)

    def _on_radius_spin_changed(self, r: float) -> None:
        iv = int(round(r * 10.0))
        if self.slider_obs_radius.value() != iv:
            self.slider_obs_radius.blockSignals(True)
            self.slider_obs_radius.setValue(iv)
            self.slider_obs_radius.blockSignals(False)
        self._resize_selected_obstacle(r)

    def _resize_selected_obstacle(self, new_radius: float) -> None:
        if self.selected_obs_idx is not None and 0 <= self.selected_obs_idx < len(self.obstacles):
            obs = self.obstacles[self.selected_obs_idx]
            self.obstacles[self.selected_obs_idx] = CircleObstacle(obs.x, obs.y, float(new_radius))
            self._invalidate_plan()
            self._redraw_workspace()

    def _load_default_map(self) -> None:
        if self._is_planning():
            return
        self.start_xy = (2.0, 2.0)
        self.goal_xy = (30.0, 24.0)
        self.obstacles = list(Environment.default().circle_obstacles)
        self.selected_obs_idx = None
        self._invalidate_plan()
        self._redraw_workspace()

    def _load_dense_map(self) -> None:
        if self._is_planning():
            return
        self.start_xy = (2.0, 2.0)
        self.goal_xy = (46.0, 26.0)
        self.obstacles = list(Environment.dense_benchmark().circle_obstacles)
        self.selected_obs_idx = None
        self._invalidate_plan()
        self._redraw_workspace()

    def _clear_obstacles(self) -> None:
        if self._is_planning():
            return
        self.obstacles.clear()
        self.selected_obs_idx = None
        self._invalidate_plan()
        self._redraw_workspace()

    def _build_env(self) -> Environment:
        return Environment(
            x_range=self.x_range,
            y_range=self.y_range,
            circle_obstacles=self.obstacles,
            safety_margin=self.spin_margin.value(),
        )

    def _hit_test_obstacle(self, x: float, y: float) -> Optional[int]:
        for idx in range(len(self.obstacles) - 1, -1, -1):
            obs = self.obstacles[idx]
            if math.hypot(x - obs.x, y - obs.y) <= obs.radius + 0.6:
                return idx
        return None

    def _clamp_xy(self, x: float, y: float, pad: float = 0.6) -> Tuple[float, float]:
        cx = float(np.clip(x, self.x_range[0] + pad, self.x_range[1] - pad))
        cy = float(np.clip(y, self.y_range[0] + pad, self.y_range[1] - pad))
        return cx, cy

    def _on_canvas_press(self, event) -> None:
        if event.inaxes != self.map_ax or event.xdata is None or event.ydata is None:
            return
        if self._is_planning():
            return

        x, y = float(event.xdata), float(event.ydata)

        # Right-click deletes obstacle under cursor in any mode
        if event.button == 3:
            idx = self._hit_test_obstacle(x, y)
            if idx is not None:
                self.obstacles.pop(idx)
                self.selected_obs_idx = None
                self._invalidate_plan()
                self._redraw_workspace()
            return

        if event.button != 1:
            return

        if self.interaction_mode == "start":
            self.start_xy = self._clamp_xy(x, y, max(0.5, self.spin_margin.value() + 0.1))
            self._invalidate_plan()
            self._redraw_workspace()
            return

        if self.interaction_mode == "goal":
            self.goal_xy = self._clamp_xy(x, y, max(0.5, self.spin_margin.value() + 0.1))
            self._invalidate_plan()
            self._redraw_workspace()
            return

        if self.interaction_mode == "add_obs":
            r = self.spin_obs_radius.value()
            cx, cy = self._clamp_xy(x, y, 0.5)
            self.obstacles.append(CircleObstacle(cx, cy, r))
            self.selected_obs_idx = len(self.obstacles) - 1
            self._invalidate_plan()
            self._redraw_workspace()
            return

        if self.interaction_mode == "del_obs":
            idx = self._hit_test_obstacle(x, y)
            if idx is not None:
                self.obstacles.pop(idx)
                self.selected_obs_idx = None
                self._invalidate_plan()
                self._redraw_workspace()
            return

        # Select / Drag mode
        if math.hypot(x - self.start_xy[0], y - self.start_xy[1]) <= 1.4:
            self._drag_target = ("start", -1)
            self.selected_obs_idx = None
            return
        if math.hypot(x - self.goal_xy[0], y - self.goal_xy[1]) <= 1.4:
            self._drag_target = ("goal", -1)
            self.selected_obs_idx = None
            return

        idx = self._hit_test_obstacle(x, y)
        if idx is not None:
            self.selected_obs_idx = idx
            self._drag_target = ("obs", idx)
            obs = self.obstacles[idx]
            self.spin_obs_radius.blockSignals(True)
            self.slider_obs_radius.blockSignals(True)
            self.spin_obs_radius.setValue(obs.radius)
            self.slider_obs_radius.setValue(int(round(obs.radius * 10.0)))
            self.spin_obs_radius.blockSignals(False)
            self.slider_obs_radius.blockSignals(False)
            self._redraw_workspace()
        else:
            self.selected_obs_idx = None
            self._redraw_workspace()

    def _on_canvas_move(self, event) -> None:
        if self._drag_target is None or event.inaxes != self.map_ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        x, y = float(event.xdata), float(event.ydata)
        kind, idx = self._drag_target
        if kind == "start":
            self.start_xy = self._clamp_xy(x, y, max(0.5, self.spin_margin.value() + 0.1))
        elif kind == "goal":
            self.goal_xy = self._clamp_xy(x, y, max(0.5, self.spin_margin.value() + 0.1))
        elif kind == "obs" and 0 <= idx < len(self.obstacles):
            cx, cy = self._clamp_xy(x, y, 0.5)
            self.obstacles[idx] = CircleObstacle(cx, cy, self.obstacles[idx].radius)
        self._invalidate_plan()
        self._redraw_workspace()

    def _on_canvas_release(self, _event) -> None:
        self._drag_target = None

    def _on_canvas_scroll(self, event) -> None:
        if self._is_planning() or event.inaxes != self.map_ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        idx = self._hit_test_obstacle(float(event.xdata), float(event.ydata))
        if idx is not None:
            self.selected_obs_idx = idx
            delta = 0.25 if event.button == "up" else -0.25
            new_r = float(np.clip(self.obstacles[idx].radius + delta, 0.5, 8.0))
            self.spin_obs_radius.setValue(new_r)

    # ------------------------------------------------------------------
    # Planning Lifecycle
    # ------------------------------------------------------------------
    def _is_planning(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _invalidate_plan(self) -> None:
        self._stop_playback()
        self.last_planner = None
        self.last_result = None
        self.last_mpc = None
        self.last_snapshot = None
        self._exec_states = None
        self.btn_play.setEnabled(False)
        self.btn_export.setEnabled(False)
        self.slider_timeline.setEnabled(False)
        self.slider_timeline.setRange(0, 0)
        self.progress_bar.setValue(0)
        self._set_status_badge("READY", ok=True)
        for _, k_val in self._kpi_labels.values():
            k_val.setText("—")
        self._redraw_telemetry_empty()

    def _build_planner_config(self) -> PlannerConfig:
        system_type = self._current_system_type()
        base = PlannerConfig.tuned_for(
            system_type,
            max_iter=self.spin_max_iter.value(),
            adaptive=self.chk_adaptive.isChecked(),
            solve_qp=self.chk_solve_qp.isChecked(),
            seed=self.spin_seed.value() if self.chk_fixed_seed.isChecked() else None,
            step_len=self.spin_step_len.value(),
            search_radius=self.spin_search_r.value(),
            safety_margin=self.spin_margin.value(),
        )
        cbf = CBFConfig(
            alpha1=self.spin_alpha1.value(),
            alpha2=self.spin_alpha2.value(),
            safety_margin=self.spin_margin.value(),
        )
        return replace(
            base,
            goal_sample_rate=self.spin_goal_rate.value(),
            cbf=cbf,
            adaptive_sampling=AdaptiveSamplingConfig(enabled=self.chk_adaptive.isChecked()),
        )

    def _start_planning(self) -> None:
        if self._is_planning():
            return

        env = self._build_env()
        margin = self.spin_margin.value()
        if not env.is_point_safe(self.start_xy[0], self.start_xy[1], margin=margin):
            QMessageBox.warning(
                self,
                "Invalid Start Position",
                "Start position is inside an obstacle or within the workspace safety margin.\n"
                "Move Start to a collision-free location and try again.",
            )
            return
        if not env.is_point_safe(self.goal_xy[0], self.goal_xy[1], margin=margin):
            QMessageBox.warning(
                self,
                "Invalid Goal Position",
                "Goal position is inside an obstacle or within the workspace safety margin.\n"
                "Move Goal to a collision-free location and try again.",
            )
            return

        self._stop_playback()
        self.selected_obs_idx = None
        self.last_result = None
        self.last_mpc = None
        self.last_snapshot = None
        self._exec_states = None

        config = self._build_planner_config()
        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_play.setEnabled(False)
        self.btn_export.setEnabled(False)
        self.slider_timeline.setEnabled(False)
        self.progress_bar.setValue(0)
        self._set_status_badge("PLANNING", ok=True)

        interval = max(5, min(20, config.max_iter // 30))
        self._prepare_live_canvas(config.max_iter)
        self.worker = PlanningWorker(
            start=self.start_xy,
            goal=self.goal_xy,
            env=env,
            config=config,
            run_mpc=self.chk_mpc.isChecked(),
            progress_interval=interval,
        )
        self.worker.progress_signal.connect(self._on_planning_progress)
        self.worker.finished_signal.connect(self._on_planning_finished)
        self.worker.error_signal.connect(self._on_planning_error)
        self.worker.start()

    def _stop_planning(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_cancel()
            self.btn_stop.setEnabled(False)
            self._set_status_badge("STOPPING", ok=False)

    def _prepare_live_canvas(self, max_iter: int) -> None:
        """Draw static workspace + telemetry axes once, then attach fast in-place live artists."""
        th = self.theme
        ax = self.map_ax
        ax.clear()
        _draw_environment(ax, self._build_env(), self.spin_margin.value(), th)
        _draw_endpoints(ax, self.start_xy, self.goal_xy, 6.0, th)

        self._live_kde_artists = []
        self._live_tree_lc = LineCollection(
            [],
            colors=th.tree_color,
            linewidths=0.8,
            alpha=th.tree_alpha,
            zorder=1.3,
            label="Search tree",
        )
        ax.add_collection(self._live_tree_lc)
        (self._live_path_glow,) = ax.plot(
            [], [], color=th.path_glow, linewidth=6.0, alpha=0.30, solid_capstyle="round", zorder=5
        )
        (self._live_path_line,) = ax.plot(
            [], [], color=th.path_color, linewidth=2.5, solid_capstyle="round", label="Best safe path", zorder=6
        )
        leg = ax.legend(
            loc="upper left",
            fontsize=8.0,
            frameon=True,
            facecolor=th.card_bg,
            edgecolor=th.card_border,
            framealpha=0.92,
            ncol=2,
        )
        for txt in leg.get_texts():
            txt.set_color(th.text_secondary)
        self.map_canvas.draw()

        # Prepare static telemetry panels for fast in-place updates
        ax0, ax1, ax2 = self.tel_axes
        for sub in self.tel_axes:
            sub.clear()
            _style_axis(sub, th)

        self._live_straight_dist = math.hypot(
            self.goal_xy[0] - self.start_xy[0], self.goal_xy[1] - self.start_xy[1]
        )
        ax0.set_title("Live Cost Convergence", fontsize=9.2, fontweight="bold", loc="left", pad=5, color=th.text_primary)
        ax0.set_xlabel("Iteration", fontsize=8.0)
        ax0.set_xlim(0, max_iter)
        ax0.axhline(self._live_straight_dist, color=th.text_muted, linestyle=":", linewidth=1.0)
        (self._live_conv_cost,) = ax0.plot([], [], color=th.u0_color, linewidth=1.6, label="Cost")
        (self._live_conv_len,) = ax0.plot([], [], color=th.path_color, linewidth=1.6, linestyle="--", label="Length")

        ax1.set_title("Exploration Progress", fontsize=9.2, fontweight="bold", loc="left", pad=5, color=th.text_primary)
        self._live_nodes_txt = ax1.text(
            0.5,
            0.55,
            f"1 node\nIter 0 / {max_iter:,}",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=th.text_primary,
            transform=ax1.transAxes,
        )

        ax2.set_title("LQR Gain Cache", fontsize=9.2, fontweight="bold", loc="left", pad=5, color=th.text_primary)
        self._live_cache_txt = ax2.text(
            0.5,
            0.55,
            "—",
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=th.clearance_color,
            transform=ax2.transAxes,
        )
        self.tel_canvas.draw()

    def _on_planning_progress(self, snap: PlanningSnapshot) -> None:
        self.last_snapshot = snap
        pct = int(round(100.0 * snap.iteration / max(1, snap.max_iter)))
        self.progress_bar.setValue(pct)

        has_path = snap.best_trajectory is not None and snap.best_trajectory.shape[0] > 1
        self._set_status_badge("OPTIMIZING" if has_path else "EXPLORING", ok=True)

        total_cache = snap.gain_cache_hits + snap.gain_cache_misses
        hit_pct = 100.0 * snap.gain_cache_hits / total_cache if total_cache > 0 else 0.0
        self._kpi_labels["length"][1].setText(f"{snap.best_path_length:.2f} m" if has_path else "Searching…")
        self._kpi_labels["cost"][1].setText(f"{snap.best_cost:.2f}" if has_path else "—")
        self._kpi_labels["nodes"][1].setText(f"{snap.tree_size:,}")
        self._kpi_labels["cache"][1].setText(f"{hit_pct:.1f}%")
        self._kpi_labels["elapsed"][1].setText(f"{snap.elapsed_seconds:.2f} s")

        # Fast in-place artist updates (no ax.clear()!)
        if self._live_tree_lc is not None and self.chk_show_tree.isChecked():
            if snap.edge_segments.shape[0] > 0:
                self._live_tree_lc.set_segments(snap.edge_segments)

        if self.chk_show_kde.isChecked() and snap.kde_grid is not None:
            for art in self._live_kde_artists:
                art.remove()
            self._live_kde_artists.clear()
            xx, yy, density = snap.kde_grid
            d_max = float(np.max(density))
            if d_max > 0.0:
                levels = np.linspace(0.08 * d_max, d_max, 8)
                cf = self.map_ax.contourf(
                    xx, yy, density, levels=levels, cmap=self.theme.kde_cmap, alpha=0.28, zorder=0.5
                )
                self._live_kde_artists.append(cf)

        if has_path and snap.best_trajectory is not None:
            xs = snap.best_trajectory[:, 0]
            ys = snap.best_trajectory[:, 1]
            if self._live_path_glow is not None:
                self._live_path_glow.set_data(xs, ys)
            if self._live_path_line is not None:
                self._live_path_line.set_data(xs, ys)

        if snap.cost_history and self._live_conv_cost is not None and self._live_conv_len is not None:
            iters = [p[0] for p in snap.cost_history]
            lens = [p[1] for p in snap.cost_history]
            costs = [p[2] for p in snap.cost_history]
            self._live_conv_cost.set_data(iters, costs)
            self._live_conv_len.set_data(iters, lens)
            y_hi = max(max(costs), self._live_straight_dist * 1.15) * 1.08
            y_lo = self._live_straight_dist * 0.90
            self.tel_axes[0].set_ylim(y_lo, y_hi)

        if self._live_nodes_txt is not None:
            self._live_nodes_txt.set_text(
                f"{snap.tree_size:,} nodes\nIter {snap.iteration:,} / {snap.max_iter:,}"
            )
        if self._live_cache_txt is not None:
            self._live_cache_txt.set_text(
                f"{hit_pct:.1f}% hit rate\n({snap.gain_cache_misses} DARE solves)"
            )

        self.map_canvas.draw_idle()
        self.tel_canvas.draw_idle()

    def _on_planning_finished(
        self,
        planner: LQRCBFRRTStar,
        result: PlanResult,
        mpc_result: Optional[MPCTrackResult],
    ) -> None:
        self.last_planner = planner
        self.last_result = result
        self.last_mpc = mpc_result
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_bar.setValue(100)

        total_cache = result.gain_cache_hits + result.gain_cache_misses
        hit_pct = 100.0 * result.gain_cache_hits / total_cache if total_cache > 0 else 0.0
        self._kpi_labels["nodes"][1].setText(f"{result.tree_size:,}")
        self._kpi_labels["cache"][1].setText(f"{hit_pct:.1f}%")
        self._kpi_labels["elapsed"][1].setText(f"{result.elapsed_seconds:.2f} s")

        if result.success:
            clr = planner.env.min_clearance(result.trajectory)
            self._set_status_badge("SAFE · OPTIMAL", ok=True)
            self._kpi_labels["length"][1].setText(f"{result.path_length:.2f} m")
            self._kpi_labels["cost"][1].setText(f"{result.total_cost:.2f}")
            self._kpi_labels["clearance"][1].setText(f"{clr:.2f} m")
            if mpc_result is not None:
                self._kpi_labels["mpc"][1].setText(f"{mpc_result.mean_tracking_error:.3f} m")
            else:
                self._kpi_labels["mpc"][1].setText("Off")

            self._prepare_execution_data()
            self.btn_play.setEnabled(True)
            self.btn_export.setEnabled(True)
            self._redraw_workspace()
            self._redraw_telemetry_result()
        else:
            self._set_status_badge("NO PATH", ok=False)
            self._kpi_labels["length"][1].setText("N/A")
            self._kpi_labels["cost"][1].setText("N/A")
            self._kpi_labels["clearance"][1].setText("N/A")
            self._kpi_labels["mpc"][1].setText("—")
            self.btn_export.setEnabled(True)
            self._redraw_workspace()
            self._redraw_telemetry_empty("No feasible collision-free path found — try more iterations.")

    def _on_planning_error(self, message: str) -> None:
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._set_status_badge("ERROR", ok=False)
        QMessageBox.critical(self, "Planner Error", message)

    # ------------------------------------------------------------------
    # Execution Playback
    # ------------------------------------------------------------------
    def _prepare_execution_data(self) -> None:
        if self.last_planner is None or self.last_result is None or not self.last_result.success:
            return
        if self.last_mpc is not None and self.last_mpc.states.shape[0] >= 2:
            self._exec_states = self.last_mpc.states
            self._exec_controls = self.last_mpc.controls
            dt = self.last_mpc.dt
            model_arg = None
            self._exec_horizons = self.last_mpc.predicted_horizons
        else:
            self._exec_states = self.last_result.trajectory
            self._exec_controls = self.last_result.controls
            dt = self.last_planner.config.lqr.dt
            model_arg = self.last_planner.model
            self._exec_horizons = None

        times, clrs, spds, hdgs = _compute_trajectory_telemetry(
            self.last_planner.env, self._exec_states, self._exec_controls, dt, model_arg
        )
        self._exec_times = times
        self._exec_clearances = clrs
        self._exec_speeds = spds
        self._exec_headings = hdgs
        self._exec_idx = 0

        self.slider_timeline.blockSignals(True)
        self.slider_timeline.setRange(0, self._exec_states.shape[0] - 1)
        self.slider_timeline.setValue(0)
        self.slider_timeline.setEnabled(True)
        self.slider_timeline.blockSignals(False)

    def _toggle_playback(self) -> None:
        if self._exec_states is None:
            return
        if self._is_playing:
            self._stop_playback()
        else:
            if self._exec_idx >= self._exec_states.shape[0] - 1:
                self._exec_idx = 0
            self._is_playing = True
            self.btn_play.setText("Pause")
            self._play_timer.start()

    def _stop_playback(self) -> None:
        self._is_playing = False
        self._play_timer.stop()
        self.btn_play.setText("Play Execution")

    def _on_speed_changed(self) -> None:
        speeds = [0.5, 1.0, 2.0, 4.0]
        self._playback_speed = speeds[self.combo_speed.currentIndex()]

    def _advance_playback(self) -> None:
        if self._exec_states is None or self._exec_times is None:
            self._stop_playback()
            return
        n = self._exec_states.shape[0]
        dt = float(self._exec_times[1] - self._exec_times[0]) if n > 1 else 0.05
        step_inc = max(1, int(round((0.033 * self._playback_speed) / max(dt, 1e-4))))
        next_idx = min(n - 1, self._exec_idx + step_inc)
        self._exec_idx = next_idx
        self.slider_timeline.blockSignals(True)
        self.slider_timeline.setValue(next_idx)
        self.slider_timeline.blockSignals(False)
        self._update_execution_frame(next_idx)
        if next_idx >= n - 1:
            self._stop_playback()

    def _on_timeline_scrub(self, idx: int) -> None:
        if self._exec_states is None:
            return
        self._exec_idx = idx
        self._update_execution_frame(idx)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _redraw_workspace(self, live_snapshot: Optional[PlanningSnapshot] = None) -> None:
        ax = self.map_ax
        ax.clear()
        th = self.theme
        env = self._build_env()
        margin = self.spin_margin.value()

        _draw_environment(ax, env, margin, th)

        # Highlight selected obstacle
        if self.selected_obs_idx is not None and 0 <= self.selected_obs_idx < len(self.obstacles):
            obs = self.obstacles[self.selected_obs_idx]
            ax.add_patch(
                patches.Circle(
                    (obs.x, obs.y),
                    obs.radius + margin + 0.35,
                    edgecolor=th.path_color,
                    facecolor="none",
                    linewidth=2.0,
                    linestyle="-",
                    zorder=4,
                )
            )

        # Optional CEM-KDE density contours
        kde_grid = None
        if self.chk_show_kde.isChecked():
            if live_snapshot is not None:
                kde_grid = live_snapshot.kde_grid
            elif self.last_planner is not None:
                kde_grid = self.last_planner.sampler.evaluate_grid_density()

        if kde_grid is not None:
            xx, yy, density = kde_grid
            d_max = float(np.max(density))
            if d_max > 0.0:
                levels = np.linspace(0.08 * d_max, d_max, 10)
                ax.contourf(xx, yy, density, levels=levels, cmap=th.kde_cmap, alpha=0.32, zorder=0.5)

        # Search Tree
        if self.chk_show_tree.isChecked():
            segments = None
            if live_snapshot is not None and live_snapshot.edge_segments.shape[0] > 0:
                segments = live_snapshot.edge_segments
            elif self.last_planner is not None and len(self.last_planner.nodes) > 1:
                seg_list = []
                for node in self.last_planner.nodes[1:]:
                    if node.parent is not None:
                        seg_list.append(((node.parent.x, node.parent.y), (node.x, node.y)))
                if seg_list:
                    segments = np.asarray(seg_list, dtype=np.float64)
            if segments is not None:
                ax.add_collection(
                    LineCollection(
                        segments,
                        colors=th.tree_color,
                        linewidths=0.75,
                        alpha=th.tree_alpha,
                        zorder=1.3,
                        label="Search tree",
                    )
                )

        # Planned Trajectory
        traj = None
        wps = None
        if live_snapshot is not None and live_snapshot.best_trajectory is not None:
            traj = live_snapshot.best_trajectory
            wps = live_snapshot.best_waypoints
        elif self.last_result is not None and self.last_result.success:
            traj = self.last_result.trajectory
            wps = self.last_result.waypoints

        if traj is not None and traj.shape[0] > 1:
            ax.plot(
                traj[:, 0], traj[:, 1], color=th.path_glow, linewidth=6.0, alpha=0.28, solid_capstyle="round", zorder=5
            )
            ax.plot(
                traj[:, 0],
                traj[:, 1],
                color=th.path_color,
                linewidth=2.4,
                solid_capstyle="round",
                label="Planned path",
                zorder=6,
            )
            if wps is not None and wps.shape[0] > 2:
                ax.scatter(
                    wps[1:-1, 0],
                    wps[1:-1, 1],
                    s=20,
                    color=th.panel_bg,
                    edgecolors=th.waypoint_color,
                    linewidths=1.1,
                    zorder=6.5,
                )

        # MPC Tracked overlay
        if live_snapshot is None and self.last_mpc is not None and self.last_mpc.states.shape[0] > 1:
            ax.plot(
                self.last_mpc.states[:, 0],
                self.last_mpc.states[:, 1],
                color=th.mpc_color,
                linestyle="--",
                linewidth=2.0,
                label="MPC tracked",
                zorder=7,
            )

        _draw_endpoints(ax, self.start_xy, self.goal_xy, 6.0, th)

        # Execution robot overlay artists
        self._robot_poly = None
        self._robot_env = None
        self._trail_glow = None
        self._trail_line = None
        self._horizon_line = None
        self._hud_text = None

        if live_snapshot is None and self._exec_states is not None and self._exec_states.shape[0] > 1:
            (self._trail_glow,) = ax.plot(
                [], [], color=th.mpc_color, linewidth=5.5, alpha=0.28, solid_capstyle="round", zorder=7.2
            )
            (self._trail_line,) = ax.plot(
                [], [], color=th.mpc_color, linewidth=2.4, solid_capstyle="round", zorder=7.4
            )
            (self._horizon_line,) = ax.plot(
                [], [], color=th.horizon_color, linewidth=2.5, zorder=7.8
            )
            self._robot_env = patches.Circle(
                (self._exec_states[0, 0], self._exec_states[0, 1]),
                max(0.35, margin),
                edgecolor=th.robot_fill,
                facecolor=th.robot_fill,
                alpha=0.20,
                linewidth=1.3,
                zorder=8.5,
            )
            ax.add_patch(self._robot_env)
            self._robot_poly = patches.Polygon(
                _robot_polygon(
                    float(self._exec_states[0, 0]),
                    float(self._exec_states[0, 1]),
                    float(self._exec_headings[0]),
                ),
                closed=True,
                facecolor=th.robot_fill,
                edgecolor=th.robot_edge,
                linewidth=1.4,
                zorder=10,
            )
            ax.add_patch(self._robot_poly)
            self._hud_text = ax.text(
                0.985,
                0.03,
                "",
                transform=ax.transAxes,
                fontsize=8.5,
                family="monospace",
                fontweight="bold",
                color=th.text_primary,
                va="bottom",
                ha="right",
                bbox=dict(boxstyle="round,pad=0.4", facecolor=th.card_bg, edgecolor=th.card_border, alpha=0.92),
                zorder=11,
            )

        leg = ax.legend(
            loc="upper left",
            fontsize=8.0,
            frameon=True,
            facecolor=th.card_bg,
            edgecolor=th.card_border,
            framealpha=0.92,
            ncol=2,
        )
        for txt in leg.get_texts():
            txt.set_color(th.text_secondary)

        self.map_canvas.draw_idle()

    def _redraw_telemetry_empty(self, msg: str = "Click 'Run Planner' to view telemetry") -> None:
        th = self.theme
        titles = ["CBF Safety Clearance", "Execution Speed Profile", "Control Effort"]
        self._playhead_lines = []
        for ax, title in zip(self.tel_axes, titles):
            ax.clear()
            _style_axis(ax, th)
            ax.set_title(title, fontsize=9.2, fontweight="bold", loc="left", pad=5, color=th.text_primary)
            ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=8.5, color=th.text_muted, transform=ax.transAxes)
        self.tel_canvas.draw_idle()

    def _redraw_telemetry_result(self) -> None:
        if self._exec_times is None or self._exec_clearances is None or self._exec_speeds is None:
            return
        th = self.theme
        margin = self.spin_margin.value()
        ax_clr, ax_spd, ax_ctrl = self.tel_axes
        for ax in self.tel_axes:
            ax.clear()
            _style_axis(ax, th)

        times = self._exec_times
        # Clearance
        ax_clr.set_title("CBF Safety Clearance", fontsize=9.2, fontweight="bold", loc="left", pad=5, color=th.text_primary)
        ax_clr.plot(times, self._exec_clearances, color=th.clearance_color, linewidth=1.7)
        ax_clr.axhline(margin, color=th.safety_line_color, linestyle="--", linewidth=1.1)
        ax_clr.fill_between(
            times, margin, self._exec_clearances, where=(self._exec_clearances >= margin), color=th.clearance_color, alpha=0.14
        )
        ax_clr.set_xlabel("Time [s]", fontsize=8.0)
        ax_clr.set_ylabel("Clearance [m]", fontsize=8.0)
        ax_clr.set_ylim(bottom=0.0)
        vl0 = ax_clr.axvline(0.0, color=th.text_secondary, linestyle=":", linewidth=1.1)

        # Speed
        ax_spd.set_title("Execution Speed Profile", fontsize=9.2, fontweight="bold", loc="left", pad=5, color=th.text_primary)
        ax_spd.plot(times, self._exec_speeds, color=th.speed_color, linewidth=1.7)
        ax_spd.fill_between(times, 0.0, self._exec_speeds, color=th.speed_color, alpha=0.14)
        ax_spd.set_xlabel("Time [s]", fontsize=8.0)
        ax_spd.set_ylabel("Speed [m/s]", fontsize=8.0)
        ax_spd.set_ylim(bottom=0.0)
        vl1 = ax_spd.axvline(0.0, color=th.text_secondary, linestyle=":", linewidth=1.1)

        # Controls
        ax_ctrl.set_title("Control Commands", fontsize=9.2, fontweight="bold", loc="left", pad=5, color=th.text_primary)
        if self._exec_controls is not None and self._exec_controls.shape[0] > 0:
            u_t = times[: self._exec_controls.shape[0]]
            model_arg = None if self.last_mpc is not None else (self.last_planner.model if self.last_planner else None)
            lbl0, lbl1 = _control_labels(model_arg)
            ax_ctrl.plot(u_t, self._exec_controls[:, 0], color=th.u0_color, linewidth=1.4, label=lbl0)
            if self._exec_controls.shape[1] > 1:
                ax_ctrl.plot(u_t, self._exec_controls[:, 1], color=th.u1_color, linewidth=1.4, label=lbl1)
            leg = ax_ctrl.legend(
                loc="upper right", fontsize=7.2, frameon=True, facecolor=th.card_bg, edgecolor=th.card_border
            )
            for txt in leg.get_texts():
                txt.set_color(th.text_secondary)
        ax_ctrl.set_xlabel("Time [s]", fontsize=8.0)
        ax_ctrl.set_ylabel("Control", fontsize=8.0)
        vl2 = ax_ctrl.axvline(0.0, color=th.text_secondary, linestyle=":", linewidth=1.1)

        self._playhead_lines = [vl0, vl1, vl2]
        self.tel_canvas.draw_idle()

    def _update_execution_frame(self, idx: int) -> None:
        if (
            self._exec_states is None
            or self._exec_times is None
            or self._exec_clearances is None
            or self._exec_speeds is None
            or self._exec_headings is None
        ):
            return
        i = int(np.clip(idx, 0, self._exec_states.shape[0] - 1))
        x_now, y_now = float(self._exec_states[i, 0]), float(self._exec_states[i, 1])
        th_now = float(self._exec_headings[i])
        t_now = float(self._exec_times[i])

        if self._trail_glow is not None and self._trail_line is not None:
            self._trail_glow.set_data(self._exec_states[: i + 1, 0], self._exec_states[: i + 1, 1])
            self._trail_line.set_data(self._exec_states[: i + 1, 0], self._exec_states[: i + 1, 1])
        if self._horizon_line is not None:
            if self._exec_horizons is not None and i < self._exec_horizons.shape[0]:
                self._horizon_line.set_data(self._exec_horizons[i, :, 0], self._exec_horizons[i, :, 1])
            else:
                self._horizon_line.set_data([], [])
        if self._robot_env is not None:
            self._robot_env.center = (x_now, y_now)
        if self._robot_poly is not None:
            self._robot_poly.set_xy(_robot_polygon(x_now, y_now, th_now))
        if self._hud_text is not None:
            self._hud_text.set_text(
                f"t = {t_now:5.2f} s  |  speed = {self._exec_speeds[i]:4.2f} m/s  |  clearance = {self._exec_clearances[i]:4.2f} m"
            )

        for vl in self._playhead_lines:
            vl.set_xdata([t_now, t_now])

        self.map_canvas.draw_idle()
        self.tel_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def _export_dashboard_png(self) -> None:
        if self.last_planner is None or self.last_result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Planning Dashboard",
            "lqr_cbf_rrt_star_dashboard.png",
            "PNG Images (*.png)",
        )
        if not path:
            return
        fig, _ = plot_plan(
            self.last_planner,
            self.last_result,
            save_path=path,
            show=False,
            show_tree=self.chk_show_tree.isChecked(),
            show_kde=self.chk_show_kde.isChecked(),
            mpc_result=self.last_mpc,
            theme=self.theme_name,
        )
        import matplotlib.pyplot as plt

        plt.close(fig)
        self._set_status_badge("EXPORTED", ok=True)


def run_app() -> int:
    """Launch the interactive LQR-CBF-RRT* desktop studio."""
    matplotlib.use("QtAgg")
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("LQR-CBF-RRT* Studio")
    app.setOrganizationName("LQRCBFRRTStar")
    window = LQRCBFRRTStarApp(initial_theme="dark")
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(run_app())
