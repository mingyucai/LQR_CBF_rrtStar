# LQR-CBF-RRT*

Safe and optimal kinodynamic motion planning combining **RRT\***, **Discrete-Time LQR** steering with gain hash-table caching, **QP-free CBF / High-Order CBF (HOCBF)** safety verification, **CEM-KDE adaptive sampling**, and a receding-horizon **MPC** tracker.

Paper: [LQR-CBF-RRT*: Safe and Optimal Motion Planning (arXiv:2304.00790)](https://arxiv.org/abs/2304.00790)

## Supported Models

| Model (`--model`) | State | Control | Safety |
|---|---|---|---|
| `single_integrator` | $[x, y]$ | $[v_x, v_y]$ | 1st-order CBF |
| `double_integrator` | $[x, y, v_x, v_y]$ | $[a_x, a_y]$ | 2nd-order HOCBF |
| `unicycle_velocity` | $[x, y, \theta]$ | $[v, \omega]$ | 2nd-order HOCBF |
| `unicycle_acceleration` | $[x, y, v, \theta]$ | $[a, \omega]$ | 2nd-order HOCBF |

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Requires Python 3.9+ and open-source dependencies (`numpy`, `scipy`, `matplotlib`, `scikit-learn`; no proprietary solvers required).

## Usage

```bash
# Run planner and save summary dashboard
python -m lqr_cbf_rrt_star --model double_integrator --max-iter 600 --adaptive --track-mpc --save-plot figures/LQR-CBF_result.PNG

# Live planning dashboard + animated execution playback (light or dark theme)
python -m lqr_cbf_rrt_star --model unicycle_acceleration --max-iter 600 --adaptive --theme dark --live --animate-execution

# Export animated planning and execution GIFs
python -m lqr_cbf_rrt_star --model double_integrator --max-iter 600 --adaptive --track-mpc \
    --theme dark --save-planning-gif figures/planning.gif --save-execution-gif figures/execution.gif
```

### Tests

```bash
pytest
```

## macOS Desktop App

Build and run the interactive desktop studio (select dynamics model, place/drag Start, Goal, and resizable circular obstacles, tune LQR/CBF/sampling parameters, watch live planning, and play back execution telemetry):

```bash
# 1. Create a virtual environment and install app + packaging dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[app]"

# 2. Run directly from source
lqr-cbf-rrt-star-app

# 3. Or package into a standalone double-clickable macOS .app bundle
./packaging/build_macos_app.sh
open dist/LQR-CBF-RRT-Star.app
```

To share the built app with another Mac user (same CPU architecture), compress it with `ditto` to preserve symlinks and signatures:

```bash
ditto -c -k --sequesterRsrc --keepParent dist/LQR-CBF-RRT-Star.app LQR-CBF-RRT-Star.zip
```

*(On another Mac, right-click → **Open** on first launch, or run `xattr -cr LQR-CBF-RRT-Star.app`.)*

## Simulation and Experiment

### Planning & Telemetry Dashboard
![LQR-CBF-RRT* Dashboard](figures/LQR-CBF_result.PNG)

### Hardware Platform
Validated on a customized DJI RoboMaster with four omnidirectional wheels, a Raspberry Pi running ROS 2, and OptiTrack motion capture.

![robomaster](https://github.com/gy2256/LQR_CBF_rrtStar/assets/4914320/23220614-9310-456b-9284-09b54919f60a)

### Real Hardware Experiment
Online MPC tracking of the generated optimal trajectory on the RoboMaster platform:

https://github.com/gy2256/LQR_CBF_rrtStar/assets/4914320/4c86de33-fe37-4533-afbd-0b2c71a4ca7e

## Citation

```bibtex
@misc{yang2023lqrcbfrrt,
      title={LQR-CBF-RRT*: Safe and Optimal Motion Planning},
      author={Guang Yang and Mingyu Cai and Ahmad Ahmad and Amanda Prorok and Roberto Tron and Calin Belta},
      year={2023},
      eprint={2304.00790},
      archivePrefix={arXiv},
      primaryClass={cs.RO}
}
```

## Credit & Contributors

- Trajectory interpolation concepts inspired by [PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics).
- Contributors: Guang Yang, Mingyu Cai, Ahmad G. Ahmad
