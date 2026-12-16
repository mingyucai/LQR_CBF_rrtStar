"""PlannerFactory: Composition root assembling matched model, CBF, steerer, and sampler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, TYPE_CHECKING

from lqr_cbf_rrt_star.adaptive_sampling import (
    CEMAdaptiveSampler,
    SamplingStrategy,
    UniformGoalBiasedSampler,
)
from lqr_cbf_rrt_star.cbf import (
    CBFSafetyFilter,
    QPFreeCBFFilter,
    SafetyFilterStrategy,
    SLSQPCBFQPFilter,
)
from lqr_cbf_rrt_star.config import PlannerConfig
from lqr_cbf_rrt_star.dynamics import DynamicalModel, ModelRegistry
from lqr_cbf_rrt_star.env import Environment
from lqr_cbf_rrt_star.lqr_planner import LQRSteerer

if TYPE_CHECKING:
    from lqr_cbf_rrt_star.rrt_star import LQRCBFRRTStar


@dataclass(frozen=True)
class PlannerComponents:
    """Cohesive bundle of instantiated planner dependencies."""

    env: Environment
    model: DynamicalModel
    cbf_filter: CBFSafetyFilter
    safety_strategy: SafetyFilterStrategy
    steerer: LQRSteerer
    sampler: SamplingStrategy


class PlannerFactory:
    """Factory assembling a matched family of LQR-CBF-RRT* components from ``PlannerConfig``."""

    @staticmethod
    def create_environment(config: PlannerConfig) -> Environment:
        return Environment.default(safety_margin=config.cbf.safety_margin)

    @staticmethod
    def create_model(config: PlannerConfig) -> DynamicalModel:
        return ModelRegistry.create(config.system_type, config.lqr)

    @staticmethod
    def create_safety_filter(
        env: Environment, config: PlannerConfig
    ) -> Tuple[CBFSafetyFilter, SafetyFilterStrategy]:
        evaluator = CBFSafetyFilter(env, config.cbf)
        strategy: SafetyFilterStrategy = (
            SLSQPCBFQPFilter(evaluator) if config.solve_qp else QPFreeCBFFilter(evaluator)
        )
        return evaluator, strategy

    @staticmethod
    def create_steerer(
        model: DynamicalModel,
        cbf_filter: CBFSafetyFilter,
        safety_strategy: SafetyFilterStrategy,
        config: PlannerConfig,
    ) -> LQRSteerer:
        return LQRSteerer(
            model=model,
            cbf_filter=cbf_filter,
            config=config.lqr,
            safety_strategy=safety_strategy,
        )

    @staticmethod
    def create_sampler(
        env: Environment,
        goal_xy: Tuple[float, float],
        config: PlannerConfig,
    ) -> SamplingStrategy:
        if config.adaptive_sampling.enabled:
            return CEMAdaptiveSampler(
                env=env,
                config=config.adaptive_sampling,
                goal_xy=goal_xy,
                goal_sample_rate=config.goal_sample_rate,
                safety_margin=config.cbf.safety_margin,
            )
        return UniformGoalBiasedSampler(
            env=env,
            goal_xy=goal_xy,
            goal_sample_rate=config.goal_sample_rate,
            safety_margin=config.cbf.safety_margin,
        )

    @classmethod
    def create_components(
        cls,
        goal_xy: Tuple[float, float],
        config: PlannerConfig,
        env: Optional[Environment] = None,
    ) -> PlannerComponents:
        resolved_env = env or cls.create_environment(config)
        model = cls.create_model(config)
        cbf_filter, safety_strategy = cls.create_safety_filter(resolved_env, config)
        steerer = cls.create_steerer(model, cbf_filter, safety_strategy, config)
        sampler = cls.create_sampler(resolved_env, goal_xy, config)
        return PlannerComponents(
            env=resolved_env,
            model=model,
            cbf_filter=cbf_filter,
            safety_strategy=safety_strategy,
            steerer=steerer,
            sampler=sampler,
        )

    @classmethod
    def create_planner(
        cls,
        start: Sequence[float],
        goal: Sequence[float],
        config: Optional[PlannerConfig] = None,
        env: Optional[Environment] = None,
    ) -> "LQRCBFRRTStar":
        from lqr_cbf_rrt_star.rrt_star import LQRCBFRRTStar

        cfg = config or PlannerConfig()
        goal_xy = (float(goal[0]), float(goal[1]))
        components = cls.create_components(goal_xy=goal_xy, config=cfg, env=env)
        return LQRCBFRRTStar(
            start=start,
            goal=goal,
            env=components.env,
            config=cfg,
            model=components.model,
            cbf_filter=components.cbf_filter,
            steerer=components.steerer,
            sampler=components.sampler,
        )
