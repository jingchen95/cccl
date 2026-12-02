# Prospective scoring scope after first capture

Recorded before capture2248600 has produced any GPU data or any candidate has
been selected/frozen. This is the root coordinator's modelling decision; it
does not describe new measurements or change K, deadlines or margin policies.
The original strict component loader remains unchanged as historical code.

The next scorer consumes accepted operator observations and partial auxiliary
observations directly. It will not invent a complete auxiliary measurement CSV
to satisfy a software schema. Its inputs and output identify measured and
assumed terms separately.

| Term | Primary treatment | Evidence and limit |
|---|---|---|
| Compute and batch init | Per-op host duration and whole-board energy at each requested point | New implementation-matched profiler; includes its launch gaps/idle already |
| Pull time | Per-GPU reference-trace median, transferred across K and requested clocks | Same bytes/code path; transfer is an assumption, checked against the existing three-K references |
| Request service time | Per-GPU measured up/down median, transferred to same-direction pairs/K | Current driver only; no old9.1ms/544mJ constants |
| Additional dispatch | Zero *additional model term* above the profiler loop | Unmodelled residual, not a measured zero or a claim that CUDASTF overhead vanishes; compare reference diagnostics |
| Idle power |112W locked /58.8W unlocked as historical-platform transfer assumptions | Bind `region_scheduler_sim/platforms.py`; not newly measured and no old curves/energy_scale loaded |
| Pull/control energy | Assumed idle power × corresponding observed duration | Approximation, not a component energy measurement; ±50% power sensitivity reported separately |
| Post-return clock response | Primary uses target-point steady-state operator costs with no added idle stall | Nominal transient approximation, not proof of instantaneous application; actual driver adds no settling wait here |

The first matching frequency query is an observation upper bound, not the
length of a blocked GPU interval. Keep it, its sampling/rounding uncertainty
and NOT_OBSERVED records. The old lag-as-idle calculation can be a conservative
timing sensitivity, never a measured stall or benefit cutoff. Hardware timing
must test the nominal approximation. If reference diagnostics reveal a concrete
missing effect, amend the model openly before selection; do not fit candidate
comparison outcomes.

Board energy over operator/control intervals is all-in. Only the remaining
allocated-GPU idle tails are added, avoiding a second idle charge. Every
assumption stays visible in predictions and later error analysis.

The restricted exact static solver includes per-GPU unlocked0 as well as all
63 locked points; uniform-unlocked is also retained. Static and dynamic use
the same work, placement, order, regions and slots. Keep mean-clock controls,
neighbour uniform points, both margin policies and all K values. If no distinct
dynamic candidate is predicted feasible, retain a prospectively labelled
late diagnostic instead of deleting that side of the comparison. A late
configuration receives no feasible-energy win.

Actual exports remain `DRAFT_NOT_FROZEN` until the root binds complete choices,
references, measurement order, runtime evidence and resource budget. No claim
of fully measured auxiliary costs, unrestricted optimality or a positive
dynamic-frequency result follows from this model decision.
