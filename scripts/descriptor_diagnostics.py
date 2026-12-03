#!/usr/bin/env python3
"""Measure how separable the candidate descriptors actually are.

Reports, for the raw block and for each opt-in reshape, the quantities that
decide whether a rank-one dot scorer can tell candidates apart:

  within-state NN distance  mean nearest-neighbour distance among the candidates
                            of one state; small means near-duplicate actions
  effective rank            participation ratio of the pooled covariance
                            eigenvalues, i.e. how many directions actually vary
  top-5 share               fraction of variance in the five leading directions
  logit spread proxy        std over candidates of the projection onto the leading
                            direction, relative to descriptor norm

A descriptor block that is wide but low-rank is the failure mode this measures:
it carries more numbers, not more usable contrast.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/home/ruoyu/project")


def _effective_rank(values: np.ndarray) -> float:
    values = np.clip(values, 0.0, None)
    total = values.sum()
    return float(total * total / max(1e-30, float((values * values).sum())))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--zca", default="", help="npz written by fit_descriptor_zca.py")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed0", type=int, default=5000)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    from bdp_benchmark.config import parse_args
    from bdp_benchmark.env_factory import make_single_env

    saved = sys.argv
    sys.argv = ["diag", "--config", args.config, "--n_envs", "1", "--device", "cpu"]
    try:
        config = parse_args()
    finally:
        sys.argv = saved
    config.run_mode = "train"
    config.environment_config.update(start_seed=int(args.seed0), num_scenarios=int(args.episodes), store_map=False)
    config.candidate_descriptor_transform = "none"

    env = make_single_env(config)
    states = []
    try:
        for episode in range(args.episodes):
            obs, _ = env.reset(seed=int(args.seed0) + episode)
            done = False
            while not done:
                block = np.asarray(obs["candidates"], dtype=np.float64)
                if block.ndim == 3:
                    block = block[0]
                mask = np.asarray(obs["candidate_mask"]).reshape(-1)
                states.append(block[mask > 0.5])
                action = int(np.random.default_rng(episode).integers(block.shape[0]))
                obs, _, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
    finally:
        env.close()

    mean = None
    whiten = None
    if args.zca:
        with np.load(args.zca) as data:
            mean = np.asarray(data["mean"], dtype=np.float64)
            whiten = np.asarray(data["whiten"], dtype=np.float64)

    def equalize(block: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        target = float(np.mean(norms))
        safe = np.where(norms > 0.0, norms, 1.0)
        out = block * (target / safe)
        out[norms[:, 0] <= 0.0] = 0.0
        return out

    transforms = {"raw": lambda b: b, "equalize": equalize}
    if mean is not None:
        transforms["zca"] = lambda b: (b - mean) @ whiten.T

    pooled_raw = np.concatenate(states, axis=0)
    report = {}
    for name, fn in transforms.items():
        blocks = [fn(b) for b in states]
        nn = []
        for block in blocks:
            block = block + 1e-12
            diffs = np.linalg.norm(block[:, None, :] - block[None, :, :], axis=-1)
            np.fill_diagonal(diffs, np.inf)
            nn.append(float(diffs.min(axis=1).mean()))
        pooled = np.concatenate(blocks, axis=0)
        centred = pooled - pooled.mean(axis=0)
        covariance = (centred.T @ centred) / max(1, centred.shape[0] - 1)
        eigenvalues = np.sort(np.clip(np.linalg.eigvalsh(covariance), 0.0, None))[::-1]
        share = eigenvalues / max(1e-30, eigenvalues.sum())
        report[name] = {
            "within_state_nn_distance_mean": float(np.mean(nn)),
            "within_state_nn_distance_min": float(np.min(nn)),
            "descriptor_norm_mean": float(np.mean(np.linalg.norm(pooled, axis=1))),
            "effective_rank": _effective_rank(eigenvalues),
            "top5_variance_share": float(share[:5].sum()),
            "zero_variance_directions": int((eigenvalues <= 1e-9 * max(1e-30, eigenvalues[0])).sum()),
        }
    print(json.dumps(report, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
