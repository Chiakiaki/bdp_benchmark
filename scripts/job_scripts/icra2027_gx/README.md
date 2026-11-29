# GX (geometry-stress) job configs — 5 arms x 2 algorithms

Deltas vs the paper protocol, applied identically to every arm:

| key | paper | GX |
|---|---|---|
| `environment_config.map` | 3 | **6** |
| `environment_config.traffic_density` | 0.1 | **0.05** |

plus, only for the arms that actually consume candidate descriptors:

| key | paper | GX |
|---|---|---|
| `frenet.trajectory_horizon_s` | 2.0 | **3.0** |
| `frenet.trajectory_sample_count` | 11 | **21** (descriptor 55 -> 105 dims) |

The two native categorical/end-to-end arms generate no descriptors, so their
`frenet` block is absent exactly as in the paper configs.

## Mapping to the 5 x 2 table

| row | PPO config | status | TRPO config | status |
|---|---|---|---|---|
| PPOBDP_BDP | `already_satisfied/gx_ppo_ppobdp_bdp_12mps.yaml` | **already trained** | `gx_trpo_ppobdp_bdp_12mps.yaml` | to submit |
| PPO_c | `already_satisfied/gx_ppo_ppo_c_12mps.yaml` | **already trained** | `gx_trpo_ppo_c_12mps.yaml` | to submit |
| PPOBDP_native | `gx_ppo_ppobdp_native_12mps.yaml` | to submit | `gx_trpo_ppobdp_native_12mps.yaml` | to submit |
| PPO_native_c | `gx_ppo_ppo_native_c_12mps.yaml` | to submit | `gx_trpo_ppo_native_c_12mps.yaml` | to submit |
| PPO_native_end2end | `gx_ppo_ppo_native_end2end_12mps.yaml` | to submit | `gx_trpo_ppo_native_end2end_12mps.yaml` | to submit |

**Do not resubmit the two files under `already_satisfied/`.** They are kept only
as the canonical definition of the GX protocol. The completed runs already
satisfy those rows:

| row | run dir (seed 41; seeds 42/43 also exist) |
|---|---|
| PPOBDP_BDP | `icra2027_extra_alienware_m17/runs/20261128_195003_gx_ppo_bdp_12mps_s41` |
| PPO_c | `icra2027_extra_alienware_m17/runs/20261128_212418_gx_ppo_cat_12mps_s41` |

Alignment was verified by resolving each config through `bdp_benchmark.config`
and diffing against the completed runs' `resolved_config.yaml`: **zero material
differences**, only `runtime.run_name` differs.

So the table needs **8 new jobs**: 3 PPO native rows + 5 TRPO rows.
