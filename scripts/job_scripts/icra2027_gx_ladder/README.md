# Environment ladder for the mechanism claim

## The prediction being tested

The BDP advantage is claimed to come from the candidate descriptor carrying
information about the vehicle's future motion and the road/lane structure
ahead. If that is the mechanism, the advantage should satisfy two constraints:

1. It should appear **on the training distribution**, not only under shift.
2. In the interface where the descriptor *is* the executed trajectory
   (arms without a `native` tag) it should **grow as the descriptor carries
   more of the road ahead**. In the native interface, where the descriptor
   does not describe what is executed, no such growth is predicted.

## The ladder

Each rung changes only how much future road the descriptor covers. Pairs are
matched: identical except `policy_mode`. Baseline rung E1 is the existing GX
protocol (`trajectory_horizon_s 3.0`, `trajectory_sample_count 21`,
descriptor 105-D).

| rung | change vs E1 | descriptor | predicted BDP-cat difference |
|---|---|---|---|
| E1 (done) | — | 105-D | baseline |
| **E2** | `trajectory_horizon_s 3.0 -> 4.0`, `sample_count 21 -> 31` | 155-D | **larger** |

Further rungs (speed ceiling 80 km/h, or combinations) are held back until E2
is read, so that the ladder stays one-change-at-a-time.

## Why this is not config fishing

The rung is chosen by the mechanism, and the claim it supports is a **monotone
ordering** over rungs, not "the rung where BDP wins". A flat or inverted
difference under E2 falsifies the mechanism story just as usefully as a larger
difference supports it. All rungs are reported.

## Not on this ladder

The native arms. Under the native contract the descriptor is a predicted
future, not the executed action, so the mechanism predicts no systematic
advantage there. They are the control condition, not a rung.
