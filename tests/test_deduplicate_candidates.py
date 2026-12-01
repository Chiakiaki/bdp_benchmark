"""Backward-compatibility guard for the redundant-descriptor switch.

The switch must be inert when absent from a jobscript, because this repository
is shared: an old bundle that never mentions it has to behave exactly as before.
"""
from __future__ import annotations

import numpy as np
import pytest
import yaml

from bdp_benchmark.config import parse_args
from bdp_benchmark.env_factory import generation_config_from_args, make_single_env

LEGACY = ("scripts/job_scripts/icra2027_trpo_vs_ppo_12mps/"
          "metadrive_frenet_pid_v3_bdp_frenet_trpo_12mps_benchmark.yaml")


def _parse(path, *extra):
    import sys
    sys.argv = ["p", "--config", str(path), "--n_envs", "1", "--device", "cpu", *extra]
    args = parse_args()
    args.run_mode = "train"
    return args


def _observe(args):
    env = make_single_env(args)
    try:
        obs, _ = env.reset(seed=9001)
        inner = env
        while not hasattr(inner, "adapter"):
            inner = inner.env
        inner.build_candidate_set()
        return (np.asarray(obs["candidates"]), np.asarray(obs["candidate_mask"]), inner._canonical_index)
    finally:
        env.close()


def test_switch_defaults_off_when_absent_from_jobscript():
    raw = yaml.safe_load(open(LEGACY, encoding="utf-8"))
    assert "deduplicate_candidates" not in raw.get("frenet", {})
    generation = generation_config_from_args(_parse(LEGACY))
    assert generation.deduplicate_candidates is False
    assert generation.dedup_tolerance == pytest.approx(1e-6)


def test_switch_absent_leaves_observation_untouched():
    candidates, mask, canonical = _observe(_parse(LEGACY))
    assert np.all(mask == 1.0)
    assert canonical is None


def test_switch_on_masks_duplicates_without_changing_the_action_set():
    candidates_off, mask_off, _ = _observe(_parse(LEGACY))
    candidates_on, mask_on, canonical = _observe(_parse(LEGACY, "--deduplicate_candidates"))
    # The action set is identical; only probability mass on copies is removed.
    assert np.array_equal(candidates_off, candidates_on)
    assert mask_on.sum() <= mask_off.sum()
    assert canonical is not None
    duplicates = np.flatnonzero(mask_on.reshape(-1) == 0.0)
    for index in duplicates:
        representative = int(canonical[index])
        assert np.allclose(candidates_off[index], candidates_off[representative], atol=1e-6)


def test_switch_rejected_for_native_controller():
    """The descriptor is not the executed action there, so folding indices
    would rewrite the physics action silently."""
    path = ("scripts/job_scripts/icra2027_gx/"
            "gx_ppo_ppobdp_native_12mps.yaml")
    args = _parse(path, "--deduplicate_candidates")
    env = make_single_env(args)
    try:
        # reset() already materialises a candidate set, so the guard fires there.
        with pytest.raises(ValueError, match="only valid for Frenet-PID"):
            env.reset(seed=9001)
    finally:
        env.close()
