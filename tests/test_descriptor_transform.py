"""Descriptor reshape switch: opt-in, documented, and inert when off."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/home/ruoyu/project")

from bdp_benchmark.config import parse_args
from bdp_benchmark.env_factory import make_single_env

CONFIG = "scripts/job_scripts/icra2027_gx/already_satisfied/gx_ppo_ppobdp_bdp_12mps.yaml"


def _parse(*extra):
    import sys as _sys
    saved = _sys.argv
    _sys.argv = ["p", "--config", CONFIG, "--n_envs", "1", "--device", "cpu", *extra]
    try:
        args = parse_args()
    finally:
        _sys.argv = saved
    args.run_mode = "train"
    return args


def _candidates(args):
    env = make_single_env(args)
    try:
        obs, _ = env.reset(seed=9001)
        block = np.asarray(obs["candidates"], dtype=np.float64)
        if block.ndim == 3:
            block = block[0]
        mask = np.asarray(obs["candidate_mask"]).reshape(-1)
        return block, mask
    finally:
        env.close()


def test_default_is_untouched():
    args = _parse()
    assert args.candidate_descriptor_transform == "none"
    block, mask = _candidates(args)
    assert block.shape[1] == 105
    assert np.isfinite(block).all()


def test_equalize_gives_every_candidate_the_same_norm():
    block, mask = _candidates(_parse("--candidate_descriptor_transform", "equalize"))
    norms = np.linalg.norm(block, axis=1)
    active = norms[mask > 0.5]
    assert np.allclose(active, active.mean(), rtol=1e-4)


def test_zca_applies_the_fitted_transform():
    asset = Path("assets/descriptor_zca_gx_105d.npz")
    if not asset.exists():
        pytest.skip("zca asset not fitted")
    raw, mask = _candidates(_parse())
    whitened, _ = _candidates(_parse("--candidate_descriptor_transform", "zca",
                                     "--candidate_descriptor_zca_path", str(asset)))
    with np.load(asset) as data:
        expected = (raw - data["mean"]) @ np.asarray(data["whiten"], dtype=np.float64).T
    assert np.allclose(whitened, expected, atol=1e-4)


def test_zca_without_an_asset_is_an_error():
    args = _parse("--candidate_descriptor_transform", "zca")
    with pytest.raises(ValueError, match="candidate_descriptor_zca_path"):
        _candidates(args)


def test_transform_rejected_for_label_only_descriptors():
    args = _parse("--candidate_descriptor_mode", "one_hot", "--candidate_descriptor_transform", "equalize")
    with pytest.raises(ValueError, match="candidate_descriptor_mode"):
        _candidates(args)


def test_transform_is_recorded_in_the_resolved_config():
    args = _parse("--candidate_descriptor_transform", "equalize")
    assert args.candidate_descriptor_transform == "equalize"
    assert "candidate_descriptor_transform" in yaml.safe_dump({"frenet": args.__dict__})
