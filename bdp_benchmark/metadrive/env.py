"""Sidecar Gymnasium environment for MetaDrive benchmark modes."""

from __future__ import annotations

from dataclasses import replace

from typing import Any

import gymnasium as gym
import numpy as np
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.envs.scenario_env import ScenarioEnv

from bdp_benchmark.common.candidates import CandidateGenerationConfig
from bdp_benchmark.common.contracts import CandidateSet
from bdp_benchmark.common.nominal import NominalTrajectoryState
from bdp_benchmark.common.tracking import TrackerConfig

from .adapter import MetaDriveAdapter
from .policy import MetaDriveFrenetPIDPolicy, MetaDriveCurvatureFrenetPIDPolicy


FRENET_PID_MODES = ("frenet_pid", "frenet_pid_v2", "frenet_pid_v3", "frenet_pid_v3_legacy")


class MetaDriveBenchmarkEnv(gym.Wrapper):
    def __init__(
        self,
        *,
        env_id: str = "MetaDrive-v0",
        execution_mode: str,
        generation_config: CandidateGenerationConfig,
        tracker_config: TrackerConfig,
        env_config: dict[str, Any] | None = None,
        render_mode: str | None = None,
        reference_mode: str = "lane_segment",
        tracking_diagnostics: bool = False,
    ) -> None:
        if execution_mode not in ("native_controller", *FRENET_PID_MODES):
            raise ValueError(f"Unsupported MetaDrive execution mode: {execution_mode}")
        if execution_mode in ("frenet_pid_v3", "frenet_pid_v3_legacy"):
            generation_config.validate_v3()
            reference_mode = "route_continuous"
        if generation_config.include_curvature_candidates and execution_mode == "native_controller":
            raise ValueError("curvature candidates require MetaDrive Frenet-PID execution")
        pid_policy = (
            MetaDriveCurvatureFrenetPIDPolicy
            if generation_config.include_curvature_candidates else MetaDriveFrenetPIDPolicy
        )
        config = dict(env_config or {})
        config["use_render"] = render_mode == "human" or bool(config.get("use_render", False))
        if execution_mode == "native_controller":
            config["discrete_action"] = bool(config.get("discrete_action", True))
            config["use_multi_discrete"] = False
        else:
            config["agent_policy"] = pid_policy
            config["discrete_action"] = False
        env_classes = {
            "MetaDrive-v0": MetaDriveEnv,
            "metadrive-v0": MetaDriveEnv,
            "ScenarioEnv-v0": ScenarioEnv,
            "scenario-v0": ScenarioEnv,
        }
        if env_id not in env_classes:
            raise ValueError(f"Unsupported MetaDrive env_id: {env_id}. Available: {sorted(env_classes)}")
        super().__init__(env_classes[env_id](config))
        continuous_native = execution_mode == "native_controller" and not bool(self.env.config["discrete_action"])
        self._continuous_native = continuous_native
        if continuous_native:
            if not isinstance(self.action_space, gym.spaces.Box) or self.action_space.shape != (2,):
                raise RuntimeError(f"MetaDrive action space does not match expected Box(2): {self.action_space}")
        else:
            expected_actions = (
                int(self.env.config["discrete_steering_dim"]) * int(self.env.config["discrete_throttle_dim"])
                if execution_mode == "native_controller"
                else pid_policy.ACTION_COUNT
            )
            if not isinstance(self.action_space, gym.spaces.Discrete) or int(self.action_space.n) != expected_actions:
                raise RuntimeError(
                    f"MetaDrive action space does not match expected Discrete({expected_actions}): {self.action_space}"
                )
        self.execution_mode = execution_mode
        self.adapter = MetaDriveAdapter(
            self.env, generation_config, reference_mode=reference_mode,
            max_steering_rad=tracker_config.max_steering_rad,
        )
        self.tracker_config = tracker_config
        self.tracking_diagnostics = tracking_diagnostics
        self._latest_candidates: CandidateSet | None = None
        # Index remap that folds exactly-redundant candidates onto a canonical
        # representative. Identity unless deduplication is enabled.
        self._canonical_index: np.ndarray | None = None
        # Cached whitening transform for the optional ZCA descriptor reshape.
        self._zca_matrix: np.ndarray | None = None
        self._zca_mean: np.ndarray | None = None
        self._visualizer = None
        self._nominal_state = NominalTrajectoryState() if execution_mode in (
            "frenet_pid_v2", "frenet_pid_v3", "frenet_pid_v3_legacy"
        ) else None

    def _pid_policy(self) -> MetaDriveFrenetPIDPolicy:
        policy = self.env.engine.get_policy(self.env.agent.name)
        if not isinstance(policy, MetaDriveFrenetPIDPolicy):
            raise RuntimeError(f"Expected MetaDriveFrenetPIDPolicy, got {type(policy).__name__}")
        return policy

    def reset(self, **kwargs):
        self._latest_candidates = None
        self.adapter.reset()
        if self._nominal_state is not None:
            self._nominal_state.reset()
        if self._visualizer is not None:
            self._visualizer.clear()
        options = kwargs.pop("options", None)
        if options:
            raise ValueError("This MetaDrive version does not support non-empty Gymnasium reset options")
        if kwargs.get("seed") is not None:
            start = int(self.env.start_index)
            count = int(self.env.num_scenarios)
            kwargs["seed"] = start + (int(kwargs["seed"]) - start) % count
        result = self.env.reset(**kwargs)
        if self.execution_mode in FRENET_PID_MODES:
            self._pid_policy().configure_tracker(
                self.tracker_config, sample_dt=self.adapter.config.horizon_s / (self.adapter.config.sample_count - 1)
            )
        if self._nominal_state is not None:
            self._nominal_state.planning_state(self.adapter.ego_state())
        if self._visualizer is not None:
            self._visualizer.install()
        return result

    def build_candidate_set(self) -> CandidateSet:
        planning_state = None
        if self._nominal_state is not None:
            planning_state = self._nominal_state.planning_state(self.adapter.ego_state())
        candidate_set = self.adapter.build_candidate_set(self.execution_mode, planning_state)
        candidate_set = self._apply_descriptor_mode(candidate_set)
        candidate_set = self._apply_descriptor_transform(candidate_set)
        candidate_set, self._canonical_index = self._deduplicate(candidate_set)
        self._latest_candidates = candidate_set
        return self._latest_candidates

    def _apply_descriptor_mode(self, candidate_set: CandidateSet) -> CandidateSet:
        """Optionally replace the trajectory descriptor with the action's one-hot label.

        ``candidate_descriptor_mode="one_hot"`` keeps the candidate count, the mask
        and the action space, but removes every piece of trajectory information
        from what the scorer sees. The dot scorer then reduces to a built-in-style
        categorical head, so training it measures the *plumbing* (wrapper, mask,
        distribution, optimiser interaction) with the descriptor contribution
        removed. Default "trajectory" returns the candidate set untouched.
        """
        mode = str(getattr(self.adapter.config, "candidate_descriptor_mode", "trajectory"))
        if mode == "trajectory":
            return candidate_set
        if mode != "one_hot":
            raise ValueError(f"unsupported candidate_descriptor_mode: {mode!r}")
        count = int(np.asarray(candidate_set.features).shape[0])
        return replace(candidate_set, features=np.eye(count, dtype=np.float32))

    def _apply_descriptor_transform(self, candidate_set: CandidateSet) -> CandidateSet:
        """Reshape the descriptor so weak per-direction contrast becomes usable.

        The raw block packs waypoints at a fixed spacing, so its norm and its
        variance per direction depend on the geometry and on the descriptor
        width. Two opt-in transforms address that:

        * ``equalize`` rescales each candidate to the per-state mean descriptor
          norm. Every candidate then carries the same magnitude, so a long or
          fast trajectory cannot dominate the score merely by being long.
        * ``zca`` applies ``W (phi - mean)`` with ``W = (Sigma + eps I)^(-1/2)``
          fitted on a probe rollout. Every direction then has unit variance,
          which is the change that can make a descriptor rich in information but
          poor in per-direction contrast separable at all.

        ``none`` (default) returns the set untouched. Transforms are skipped for
        the label-only descriptor, where they carry no meaning.
        """
        config = self.adapter.config
        transform = str(getattr(config, "candidate_descriptor_transform", "none"))
        if transform == "none":
            return candidate_set
        if str(getattr(config, "candidate_descriptor_mode", "trajectory")) != "trajectory":
            raise ValueError(
                "candidate_descriptor_transform requires candidate_descriptor_mode='trajectory'"
            )
        features = np.asarray(candidate_set.features, dtype=np.float64)
        if transform == "equalize":
            norms = np.linalg.norm(features, axis=1, keepdims=True)
            target = float(np.mean(norms))
            safe = np.where(norms > 0.0, norms, 1.0)
            scaled = features * (target / safe)
            # A candidate whose descriptor is identically zero has no direction
            # to preserve, so it is left at zero rather than blown up.
            scaled[norms[:, 0] <= 0.0] = 0.0
            return replace(candidate_set, features=scaled.astype(np.float32))
        if transform != "zca":
            raise ValueError(f"unsupported candidate_descriptor_transform: {transform!r}")
        path = str(getattr(config, "candidate_descriptor_zca_path", ""))
        if not path:
            raise ValueError("candidate_descriptor_transform='zca' requires candidate_descriptor_zca_path")
        if getattr(self, "_zca_matrix", None) is None:
            with np.load(path) as data:
                self._zca_mean = np.asarray(data["mean"], dtype=np.float64)
                self._zca_matrix = np.asarray(data["whiten"], dtype=np.float64)
            if self._zca_matrix.shape[:2] != (features.shape[1], features.shape[1]):
                raise ValueError(
                    f"zca transform was fitted for descriptor width {self._zca_matrix.shape[0]}, "
                    f"but the env produces width {features.shape[1]}"
                )
        whitened = (features - self._zca_mean) @ self._zca_matrix.T
        return replace(candidate_set, features=whitened.astype(np.float32))

    def _deduplicate(self, candidate_set: CandidateSet) -> tuple[CandidateSet, np.ndarray | None]:
        """Fold candidates with identical descriptors onto one representative.

        Redundant candidates are not distinct actions: at low speed every
        negative longitudinal command clamps to zero and produces the same
        trajectory, so the nominal K overstates the action set and the
        Boltzmann normaliser splits probability mass across copies. When
        enabled, later copies are masked out (so a descriptor-conditioned policy
        cannot spend probability on them) and any action index still pointing at
        a copy is redirected to its representative. Disabled by default, in which
        case this is a no-op and the observation is byte-identical.
        """
        config = self.adapter.config
        if not getattr(config, "deduplicate_candidates", False):
            return candidate_set, None
        if self.execution_mode == "native_controller":
            # The descriptor does not describe the executed action here, so
            # folding indices would silently rewrite the physics action.
            raise ValueError("deduplicate_candidates is only valid for Frenet-PID execution modes")
        features = np.asarray(candidate_set.features, dtype=np.float64)
        count = features.shape[0]
        canonical = np.arange(count)
        keep = np.ones(count, dtype=bool)
        tolerance = float(config.dedup_tolerance)
        for i in range(count):
            if not keep[i]:
                continue
            distances = np.linalg.norm(features[i + 1 :] - features[i], axis=1)
            duplicates = np.flatnonzero(distances <= tolerance) + i + 1
            for j in duplicates:
                canonical[j] = i
            keep[duplicates] = False
        if keep.all():
            return candidate_set, canonical
        mask = np.asarray(candidate_set.mask, dtype=np.float32).copy()
        mask[~keep] = 0.0
        return replace(candidate_set, mask=mask), canonical

    def get_visual_candidate_set(self) -> CandidateSet:
        return self._latest_candidates or self.build_candidate_set()

    def preview_pid_target(self, candidate_index: int):
        if self.execution_mode not in FRENET_PID_MODES:
            return None
        candidates = self.get_visual_candidate_set()
        policy = self._pid_policy()
        index = int(candidate_index)
        speed = None if candidates.speed_targets is None else float(candidates.speed_targets[index])
        policy.set_reference(candidates.trajectories[index], speed_target_mps=speed)
        return policy.tracker.preview_target(self.adapter.ego_state())

    def set_visual_overlay(self, overlay) -> None:
        self._visual_overlay = overlay
        if self._visualizer is not None:
            self._visualizer.set_overlay(overlay)

    def enable_visualization(self) -> None:
        from .visualizer import MetaDriveVisualizer

        if self._visualizer is None:
            self._visualizer = MetaDriveVisualizer(self)

    def step(self, action):
        if self._continuous_native:
            continuous_action = np.asarray(action, dtype=np.float32)
            if continuous_action.shape != (2,):
                raise ValueError(f"Continuous MetaDrive action must have shape (2,), got {continuous_action.shape}")
            self._latest_candidates = None
            return self.env.step(continuous_action)
        action_idx = int(action)
        if self.execution_mode in FRENET_PID_MODES:
            candidate_set = self._latest_candidates or self.build_candidate_set()
            if self._canonical_index is not None:
                action_idx = int(self._canonical_index[action_idx])
            if action_idx < 0 or action_idx >= candidate_set.trajectories.shape[0]:
                raise ValueError(f"Invalid candidate action {action_idx}")
            if self._nominal_state is not None:
                self._nominal_state.commit(candidate_set.trajectories[action_idx])
            speed = None if candidate_set.speed_targets is None else float(candidate_set.speed_targets[action_idx])
            self._pid_policy().set_reference(candidate_set.trajectories[action_idx], speed_target_mps=speed)
        self._latest_candidates = None
        observation, reward, terminated, truncated, info = self.env.step(action_idx)
        if self.tracking_diagnostics and self.execution_mode in FRENET_PID_MODES:
            from bdp_benchmark.tracking_diagnostics import tracking_errors

            errors = tracking_errors(candidate_set.trajectories[action_idx], self.adapter.ego_state())
            errors["steering_saturated"] = float(abs(self.env.agent.steering) >= 0.99)
            errors["throttle_saturated"] = float(abs(self.env.agent.throttle_brake) >= 0.99)
            errors.update(self._pid_policy().tracker.last_diagnostics)
            info["tracking"] = errors
        return observation, reward, terminated, truncated, info

    def close(self):
        if self._visualizer is not None:
            self._visualizer.close()
        return self.env.close()
