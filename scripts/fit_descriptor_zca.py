#!/usr/bin/env python3
"""Fit the whitening transform used by --candidate_descriptor_transform=zca.

Collects candidate descriptors from a probe rollout on the *training* map range,
then stores ``mean`` and ``whiten`` (W = (Sigma + eps I)^(-1/2)) so the env can
apply ``W (phi - mean)`` at run time. The transform is fitted once and reused, so
the whitening is a fixed property of the descriptor distribution rather than
something that drifts with the policy.

Shrinkage matters: whitening amplifies the directions with the least variance,
which are also the noisiest, so the diagonal is shrunk by ``eps * mean(diag)``
before inverting. ``0.01`` keeps every direction usable without blowing up noise.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/home/ruoyu/project")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="a training config whose env produces the descriptors")
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--seed0", type=int, default=5000, help="training map range start")
    parser.add_argument("--shrinkage", type=float, default=0.01)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from bdp_benchmark.config import parse_args
    from bdp_benchmark.env_factory import make_single_env

    argv = ["fit-describer-zca", "--config", args.config, "--n_envs", "1", "--device", "cpu"]
    saved = sys.argv
    sys.argv = argv
    try:
        config = parse_args()
    finally:
        sys.argv = saved
    config.run_mode = "train"
    config.environment_config.update(start_seed=int(args.seed0), num_scenarios=int(args.episodes), store_map=False)
    config.candidate_descriptor_transform = "none"   # fit on the raw block

    env = make_single_env(config)
    samples = []
    try:
        for episode in range(args.episodes):
            obs, _ = env.reset(seed=int(args.seed0) + episode)
            done = False
            while not done:
                candidates = np.asarray(obs["candidates"], dtype=np.float64)
                if candidates.ndim == 3:
                    candidates = candidates[0]
                mask = np.asarray(obs["candidate_mask"]).reshape(-1)
                samples.append(candidates[mask > 0.5])
                action = int(np.random.default_rng(episode).integers(candidates.shape[0]))
                obs, _, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
    finally:
        env.close()

    pooled = np.concatenate(samples, axis=0)
    mean = pooled.mean(axis=0)
    centred = pooled - mean
    covariance = (centred.T @ centred) / max(1, centred.shape[0] - 1)
    diagonal = float(np.mean(np.diag(covariance)))
    shrunk = covariance + args.shrinkage * diagonal * np.eye(covariance.shape[0])
    eigenvalues, eigenvectors = np.linalg.eigh(shrunk)
    eigenvalues = np.clip(eigenvalues, 1e-12, None)
    whiten = (eigenvectors * (1.0 / np.sqrt(eigenvalues))) @ eigenvectors.T

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, mean=mean, whiten=whiten)
    summary = {
        "descriptor_width": int(mean.shape[0]),
        "candidate_rows": int(pooled.shape[0]),
        "episodes": int(args.episodes),
        "shrinkage": float(args.shrinkage),
        "raw_mean_norm": float(np.mean(np.linalg.norm(pooled, axis=1))),
        "raw_min_pairwise_distance": None,
        "covariance_condition_number": float(np.linalg.cond(covariance)),
        "whitened_condition_number": float(np.linalg.cond(centred @ whiten.T)),
    }
    print(json.dumps(summary, indent=1))
    (out.with_suffix(".json")).write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
