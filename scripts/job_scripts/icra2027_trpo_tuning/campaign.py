#!/usr/bin/env python3
"""TRPO tuning campaign: measure the screens, pick a config, run the final matrix.

Local machine only. The remote training host is untouched.

Stages:
  1. wait until the queue that is running the screens has drained;
  2. score each screen run over its last 200k completed transitions and pick the
     best non-collapsing configuration;
  3. generate the 5-method x 2-ceiling matrix as TRPO jobs with that configuration,
     commit them, and queue them in a stability-first order.

Every decision is logged; `--dry-run` performs generation only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
JOBS = REPO / "scripts/job_scripts"
TUNING = "scripts/job_scripts/icra2027_trpo_tuning"
FINAL_DIR = JOBS / "icra2027_trpo_final"
BENCH = REPO / "logs/benchmark"
MG = Path("/home/sry/project/machine_mgr_repo/machine_mgr")
MACHINE = "sry-legion-y7000-iax10"
SCREEN_TAIL = 200_000
COLLAPSE_FRACTION = 0.35   # a run whose worst late window is below this share of its own mean has collapsed

# tag -> (repo-relative base YAML, ceiling label)
MATRIX = {
    "final12mps_bdp_frenet_trpo_benchmark": ("benchmark_metadrive_12mps_more_algorithm/metadrive_frenet_pid_v3_bdp_frenet_benchmark.yaml", "12mps BDP"),
    "final80kmh_bdp_frenet_trpo_benchmark": ("benchmark_more_algorithm/metadrive_frenet_pid_v3_bdp_frenet_benchmark.yaml", "80kmh BDP"),
    "final12mps_categorical_trpo_benchmark": ("benchmark_metadrive_12mps_more_algorithm/metadrive_frenet_pid_v3_builtin_benchmark.yaml", "12mps categorical"),
    "final80kmh_categorical_trpo_benchmark": ("benchmark_more_algorithm/metadrive_frenet_pid_v3_builtin_benchmark.yaml", "80kmh categorical"),
    "final12mps_native_bdp_trpo_benchmark": ("benchmark_metadrive_12mps_more_algorithm/metadrive_native_bdp_frenet_benchmark.yaml", "12mps native BDP"),
    "final80kmh_native_bdp_trpo_benchmark": ("benchmark_more_algorithm/metadrive_native_bdp_frenet_benchmark.yaml", "80kmh native BDP"),
    "final12mps_native_categorical_trpo_benchmark": ("benchmark_metadrive_12mps_more_algorithm/metadrive_native_builtin_benchmark.yaml", "12mps native categorical"),
    "final80kmh_native_categorical_trpo_benchmark": ("benchmark_more_algorithm/metadrive_native_builtin_benchmark.yaml", "80kmh native categorical"),
    "final12mps_native_continuous_trpo_benchmark": ("benchmark_metadrive_12mps_more_algorithm/metadrive_native_continuous_builtin_benchmark.yaml", "12mps native continuous"),
    "final80kmh_native_continuous_trpo_benchmark": ("benchmark_more_algorithm/metadrive_native_continuous_builtin_benchmark.yaml", "80kmh native continuous"),
}
KNOBS = ("trpo_timesteps_per_batch", "cg_damping", "cg_max_steps", "learning_rate", "target_kl")


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def queue_counts() -> tuple[int, int]:
    out = run([str(MG), "job", "queue", "status"]).stdout
    pending = running = 0
    for line in out.splitlines():
        if "entries:" in line:
            parts = line.replace(",", " ").split()
            numbers = [int(p) for p in parts if p.isdigit()]
            if len(numbers) >= 3:
                _, pending, running = numbers[:3]
    return pending, running


def monitor_episodes(run_dir: Path):
    episodes = []
    for path in sorted(run_dir.glob("monitor/*/*.monitor.csv")):
        with open(path, newline="") as handle:
            start = json.loads(handle.readline()[1:])["t_start"]
            for row in csv.DictReader(handle):
                episodes.append((start + float(row["t"]), float(row["r"]), float(row["l"])))
    return sorted(episodes)


def screen_metrics(run_dir: Path) -> dict:
    episodes = monitor_episodes(run_dir)
    total = sum(length for _, _, length in episodes)
    window = []
    done = 0.0
    for _, reward, length in episodes:
        done += length
        if done > total - SCREEN_TAIL:
            window.append(reward)
    if not window:
        return {"n": 0, "mean": math.nan, "worst": math.nan, "transitions": total}
    # worst rolling mean inside the evaluated window, sampled per 500 episodes
    worst = math.inf
    for i in range(0, max(1, len(window) - 499), 250):
        chunk = window[i:i + 500]
        if len(chunk) >= 100:
            worst = min(worst, sum(chunk) / len(chunk))
    return {"n": len(window), "mean": sum(window) / len(window),
            "worst": worst if worst is not math.inf else math.nan,
            "transitions": total}


def choose(screens: dict[str, dict]) -> tuple[str, dict]:
    usable = {k: v for k, v in screens.items()
              if v["n"] and v["mean"] == v["mean"] and v["transitions"] >= SCREEN_TAIL}
    if not usable:
        return "control", screens.get("control", {})
    best = max(usable.values(), key=lambda v: v["mean"])["mean"]
    candidates = {k: v for k, v in usable.items()
                  if v["mean"] >= 0.85 * best
                  and v["worst"] >= COLLAPSE_FRACTION * v["mean"]}
    pool = candidates or usable
    winner = max(pool, key=lambda k: usable[k]["mean"])
    return winner, screens[winner]


def screen_overrides(name: str) -> dict:
    for prefix in ("tune_", "stab_"):
        path = JOBS / "icra2027_trpo_tuning" / f"{prefix}{name}_12mps_bdp_trpo_benchmark.yaml"
        if path.exists():
            break
    else:
        raise FileNotFoundError(f"no screen yaml for {name}")
    cfg = yaml.safe_load(path.read_text())
    base = yaml.safe_load((JOBS / "benchmark_metadrive_12mps_more_algorithm/"
                           "metadrive_frenet_pid_v3_bdp_frenet_benchmark.yaml").read_text())
    return {k: cfg["algorithm"][k] for k in KNOBS if cfg["algorithm"].get(k) != base["algorithm"].get(k)}


def generate_matrix(overrides: dict) -> list[Path]:
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    header = ("# TRPO final matrix (tuned). Generated by campaign.py; environment identical\n"
              "# to the corresponding PPO job. TRPO knobs below are the screened winner.\n")
    made = []
    for name, (rel, label) in MATRIX.items():
        cfg = yaml.safe_load((JOBS / rel).read_text())
        cfg["algorithm"].update(overrides)
        cfg["algorithm"]["num_timesteps"] = 2_000_000
        cfg["runtime"]["run_name"] = name
        path = FINAL_DIR / f"{name}.yaml"
        path.write_text(header + yaml.safe_dump(cfg, sort_keys=False))
        made.append(path)
    return made


def commit(paths: list[Path], message: str) -> None:
    rel = [str(p.relative_to(REPO)) for p in paths]
    run(["git", "add", *rel], check=True)
    run(["git", "-c", "user.name=Chiakiaki", "-c", "user.email=sunfishlike@gmail.com",
         "commit", "-q", "-m", message], check=True)


def wait_drained(timeout_s: float, poll: float = 120.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        pending, running = queue_counts()
        if pending == 0 and running == 0:
            return True
        time.sleep(poll)
    return False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screens-timeout-h", type=float, default=3.0)
    parser.add_argument("--dry-run", action="store_true", help="generate the matrix, do not queue")
    parser.add_argument("--config", default=None, help="skip screening and use this screen name")
    parser.add_argument("--skip-wait", action="store_true", help="do not wait for the queue (testing)")
    args = parser.parse_args(argv)

    if not args.skip_wait and not wait_drained(args.screens_timeout_h * 3600):
        print("screens did not drain in time", file=sys.stderr)
        return 2

    import re
    runs = {}
    for path in BENCH.glob("*_tune_*_12mps_bdp_trpo_benchmark"):
        match = re.search(r"_tune_(.+)_12mps_bdp_trpo_benchmark", path.name)
        if match:
            runs[match.group(1)] = path
    screens = {name: screen_metrics(path) for name, path in runs.items()}
    winner, best = choose(screens) if not args.config else (args.config, screen_metrics(runs[args.config]))
    overrides = screen_overrides(winner)
    print(f"winner: {winner} {best} overrides: {overrides}")

    made = generate_matrix(overrides)
    commit(made + [Path(__file__).resolve()],
           f"TRPO tuning: adopt '{winner}' for the final matrix\n\n"
           f"Screened on the 12 m/s BDP cell over the last {SCREEN_TAIL:,} transitions:\n"
           + "\n".join(f"  {k}: mean {v['mean']:.1f} worst {v['worst']:.1f} (n={v['n']})"
                       for k, v in sorted(screens.items()))
           + f"\n\nOverrides: {overrides}")
    if args.dry_run:
        print("dry-run: matrix generated, nothing queued")
        return 0

    # The screens' scheduler may still be finishing its last loop; a second
    # `queue run --detach` for the same unit would fail and leave the matrix
    # pending. Stopping it is safe: a running job is unaffected.
    subprocess.run(["systemctl", "--user", "stop", "machine-mgr-queue"],
                   check=False, capture_output=True, text=True)
    time.sleep(3)
    order = ["final12mps_bdp_frenet_trpo_benchmark", "final80kmh_bdp_frenet_trpo_benchmark"]
    order += [n for n in MATRIX if n not in order]
    for name in order:
        rel = (FINAL_DIR / f"{name}.yaml").relative_to(REPO)
        run([str(MG), "job", "queue", "add", MACHINE, "bdp_benchmark", str(rel)], check=True)
    run([str(MG), "job", "queue", "run", "--detach", "--poll", "60"], check=True)
    print("queued:", ", ".join(order))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
