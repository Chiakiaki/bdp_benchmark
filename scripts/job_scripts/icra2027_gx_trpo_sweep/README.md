# TRPO configuration sweep for the GX protocol

## Why

On the GX protocol the TRPO trajectory-tracking categorical arm reached a higher
training-tail return than the BDP arm ($649.9$ against $617.9$). If the BDP
advantage comes from the descriptor carrying future-motion and road geometry,
it should also show up \emph{on the training distribution}, not only under
shift. This sweep tests whether the TRPO optimiser configuration, rather than
the algorithm, is responsible.

## Why these particular values

The current TRPO bundle deviates from the sb3-contrib defaults in several
places. The defaults are, in the installed `sb3_contrib/trpo/trpo.py`:

| knob | current bundle | sb3-contrib default |
|---|---|---|
| `cg_damping` | 0.01 | **0.1** |
| `trpo_timesteps_per_batch` (= `n_steps`) | 1000 | **2048** |
| `batch_size` | 100 | **128** |
| `cg_max_steps` | 10 | **15** |
| `n_critic_updates` | 20 | **10** |
| `target_kl`, `gae_lambda`, `gamma` | 0.01, 0.95, 0.99 | same |

`cg_damping` regularises the Fisher matrix in the conjugate-gradient step. At
0.01 the natural-gradient step is almost unregularised; since the BDP policy's
Fisher differs from the categorical one, this is the most plausible single
cause of the gap. Variants build outward from that single knob so that any
effect can be attributed.

## Pre-registered design

Each variant is a **matched pair**: identical in every respect except
`policy_mode`, so each comparison is internally valid whatever the variant.

| variant | changes vs the current bundle | role |
|---|---|---|
| **A** | `cg_damping: 0.01 -> 0.1` | **primary hypothesis** |
| B | A + `trpo_timesteps_per_batch: 1000 -> 2048` | secondary |
| C | B + `batch_size 128`, `cg_max_steps 15`, `n_critic_updates 10` (full defaults) | secondary |

**All three variants will be reported whatever the outcome.** The primary
analysis is variant A; B and C exist to locate the cause, not to be selected
among. Choosing a variant after seeing which one favours BDP would be
selection on the outcome and is not done here.

## Runs

Six jobs, one per (variant, arm), seed 41, 2M transitions each, 8 subproc
workers, sequential through `machine_mgr job queue`.

Results land in
`/home/ruoyu/project/IEEE-conference-template-062824/icra2027_extra_alienware_m17/runs/`.
