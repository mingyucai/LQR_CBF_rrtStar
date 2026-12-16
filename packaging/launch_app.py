"""Entrypoint used by PyInstaller to launch the standalone macOS .app bundle."""

from lqr_cbf_rrt_star.app import run_app

if __name__ == "__main__":
    raise SystemExit(run_app())
