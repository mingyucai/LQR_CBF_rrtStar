"""Command-line interface for running LQR-CBF-RRT* planners and visualizations."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from lqr_cbf_rrt_star.config import PlannerConfig, SystemType
from lqr_cbf_rrt_star.env import Environment
from lqr_cbf_rrt_star.factory import PlannerFactory
from lqr_cbf_rrt_star.mpc_tracker import MPCTracker


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lqr-cbf-rrt-star",
        description="LQR-CBF-RRT*: Safe and Optimal Motion Planning",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=SystemType.SINGLE_INTEGRATOR.value,
        choices=[m.value for m in SystemType],
        help="Dynamical system model",
    )
    parser.add_argument("--start", type=float, nargs=2, default=[2.0, 2.0], help="Start (x, y)")
    parser.add_argument("--goal", type=float, nargs=2, default=[30.0, 24.0], help="Goal (x, y)")
    parser.add_argument("--max-iter", type=int, default=800, help="RRT* iterations")
    parser.add_argument("--step-len", type=float, default=6.0, help="Max steering step length")
    parser.add_argument(
        "--search-radius", type=float, default=45.0, help="RRT* gamma search radius constant"
    )
    parser.add_argument("--adaptive", action="store_true", help="Enable CEM-KDE adaptive sampling")
    parser.add_argument("--solve-qp", action="store_true", help="Enable SciPy CBF-QP safety filter")
    parser.add_argument("--track-mpc", action="store_true", help="Run MPC tracker on planned path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    # Visualization & export flags
    parser.add_argument(
        "--theme",
        type=str,
        default="light",
        choices=["light", "dark"],
        help="Visual theme for dashboards and animations",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Display real-time planning dashboard while RRT* runs",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=25,
        help="Iteration interval between live planning frames",
    )
    parser.add_argument(
        "--animate-execution",
        action="store_true",
        help="Display animated robot execution and telemetry after planning",
    )
    parser.add_argument("--compact", action="store_true", help="Use compact map-only summary plot")
    parser.add_argument("--save-plot", type=str, default=None, help="Path to save summary dashboard PNG")
    parser.add_argument(
        "--save-planning-gif",
        type=str,
        default=None,
        help="Path to export animated planning process GIF",
    )
    parser.add_argument(
        "--save-execution-gif",
        type=str,
        default=None,
        help="Path to export animated execution telemetry GIF",
    )
    parser.add_argument(
        "--save-traj",
        type=str,
        default=None,
        help="Directory to save state & control trajectories (.npy)",
    )
    parser.add_argument("--show", action="store_true", help="Display interactive summary dashboard")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    config = PlannerConfig.tuned_for(
        SystemType(args.model),
        max_iter=args.max_iter,
        adaptive=args.adaptive,
        solve_qp=args.solve_qp,
        seed=args.seed,
        step_len=args.step_len,
        search_radius=args.search_radius,
    )
    env = Environment.default(safety_margin=config.cbf.safety_margin)
    planner = PlannerFactory.create_planner(
        start=args.start, goal=args.goal, config=config, env=env
    )

    needs_interactive = args.show or args.live or args.animate_execution
    needs_plotting = (
        needs_interactive
        or args.save_plot is not None
        or args.save_planning_gif is not None
        or args.save_execution_gif is not None
    )

    live_viz = None
    if needs_plotting:
        import matplotlib

        if not needs_interactive:
            matplotlib.use("Agg")

    if args.live or args.save_planning_gif:
        from lqr_cbf_rrt_star.plotting import LivePlanningVisualizer

        live_viz = LivePlanningVisualizer(
            planner,
            theme=args.theme,
            show_live=args.live,
            record_frames=args.save_planning_gif is not None,
        )

    result = planner.plan(
        on_progress=live_viz.update if live_viz is not None else None,
        progress_interval=args.progress_interval,
    )

    if live_viz is not None:
        if args.save_planning_gif:
            out_gif = live_viz.save_gif(args.save_planning_gif)
            print(f"Saved planning animation to {out_gif}")
        live_viz.close()

    print(f"Model:          {config.system_type.value}")
    print(f"Success:        {result.success}")
    print(f"Path length:    {result.path_length:.3f} m")
    print(f"Total cost:     {result.total_cost:.3f}")
    print(f"Tree nodes:     {result.tree_size}")
    print(f"Elapsed:        {result.elapsed_seconds:.3f} s")
    print(
        f"Gain cache:     {result.gain_cache_hits} hits / {result.gain_cache_misses} misses"
    )
    if result.success:
        clearance = env.min_clearance(result.trajectory)
        print(f"Min clearance:  {clearance:.3f} m (margin={config.cbf.safety_margin:.2f} m)")

    mpc_result = None
    if result.success and args.track_mpc:
        tracker = MPCTracker()
        mpc_result = tracker.track(result.waypoints)
        print(
            f"MPC tracking:   reached={mpc_result.reached_goal}, "
            f"mean_err={mpc_result.mean_tracking_error:.3f} m, "
            f"max_err={mpc_result.max_tracking_error:.3f} m"
        )

    if result.success and args.save_traj:
        out_dir = Path(args.save_traj)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / f"state_{config.system_type.value}_traj.npy", result.trajectory)
        np.save(out_dir / f"control_{config.system_type.value}_traj.npy", result.controls)
        print(f"Saved trajectories to {out_dir}")

    if args.save_plot or args.show:
        from lqr_cbf_rrt_star.plotting import plot_plan

        plot_plan(
            planner,
            result,
            save_path=args.save_plot,
            show=args.show,
            show_kde=args.adaptive,
            mpc_result=mpc_result,
            theme=args.theme,
            compact=args.compact,
        )

    if result.success and (args.animate_execution or args.save_execution_gif):
        from lqr_cbf_rrt_star.plotting import animate_execution

        out_exec = animate_execution(
            planner,
            result,
            mpc_result=mpc_result,
            save_gif_path=args.save_execution_gif,
            show=args.animate_execution,
            theme=args.theme,
        )
        if out_exec is not None:
            print(f"Saved execution animation to {out_exec}")

    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
