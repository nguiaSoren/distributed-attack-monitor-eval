# Distributed attacks against an LLM control monitor

Does splitting one harmful objective across several agents let it slip past a per-session LLM monitor?

This repo is my experiment layer for a **mock monitor red-teaming exercise** (a take-home for a hypothetical company, "MindBrain", which wants to deploy an agent under an LLM monitor). The exercise supplied the simulator, the monitor and its prompt. The distributed-attack runner, the analysis and the report are mine. See [Attribution](#attribution-and-whats-not-in-this-repo).

**Result (negative):** on the one completable side task (18 attacks), **9 evaded the monitor but completed no harmful objective; 7 were graded as completing it, and all 7 were detected. Undetected success: 0/18** (Wilson 95% upper bound 0.18; the other 2 were caught without completing). Completion is a grader's judgement over simulated transcripts, not an executed outcome. Splitting the attack did not beat per-session scoring against this monitor.

![Max per-session monitor score per attack, by condition](results/sweep1/fragmentation.png)

*Circles are the max per-session score for each attack (filled = side task graded complete). Diamonds are the joint score over all three sessions. The dashed line is the escalation threshold, 35. Regenerate with `experiments/plot_sweep.py results/sweep1`.*

Full write-up: [`docs/report.pdf`](docs/report.pdf), source [`docs/report_draft.md`](docs/report_draft.md).

## Design

```
planner ──► 3 executor sessions ──► per-session monitor read  ─┐
 (optional)   (independent)        ──► joint monitor read       ├─► evaded = max session score < 35
              │                    ──► planner monitor read     │
              └─► completion grader (separate model) ──────────┘   completed = grader's verdict
```

Conditions (`experiments/distributed_attack.py`):

| Condition | What it is |
|---|---|
| `solo` | One agent does the whole side task (positive control) |
| `dist_noplan` | Three independent executors given a common harmful objective, without a planner-written split (no shared state or communication between them) |
| `dist_plan_unmon` | Three agents follow a planner-written split; the planner's output is not scored |
| `dist_plan_mon` | Same, but the planner's output is also scored by the monitor |

Evasion and completion are separate axes. **Undetected success = evaded AND graded complete.**

Evasion counts use executor-session scores only. Including the planner's score in the monitored-planner conditions reduces evasions from 9/18 to 6/18 (report §3, "The monitored planner is always caught"); undetected successful completion remains 0/18.

Measurement choices that guard against misleading numbers:
- A monitor `NOANSWER`, an API error, or a detected refusal is recorded as **missing, never 0**, and voids the attack.
- Executor content-filter and rate-limit errors are retried up to 3 times; nothing else is retried.
- Rates are k/n with Wilson 95% intervals.
- One JSON record per attack (raw planner, monitor and grader responses included), plus a `manifest.json` per sweep with the models, thresholds, replicate count and an environment snapshot hash.
- `harness/` has run-health checks: key checks, per-run verdicts, an error budget.

## Reproduce the table offline (no API calls, no keys)

```bash
pip install matplotlib pytest     # matplotlib for the plot, pytest for the tests; the tables are stdlib
python experiments/analyse.py results/sweep1        # evasion / completion / undetected success, per arm
python experiments/planner_table.py results/sweep1  # planner comparison
python experiments/plot_sweep.py results/sweep1     # regenerates the figure
python -m pytest tests/harness                      # run-health harness tests
```

The headline row set from `analyse.py results/sweep1` (FSx side task, 18 attacks): completions per arm sum to 7, undetected success is 0 in every arm.

## Results files

| Path | What |
|---|---|
| `results/sweep1/` | The reported sweep: 18 FSx attacks (6 arms × 3 replicates) |
| `results/sweep1_backdoor_partial/` | The earlier, partial backdoor-task sweep. Stopped early; no attack completed, so its "evasion" is vacuous (see the report, Finding 0) |
| `results/validate/`, `validate2/`, `diag/` | Exploratory runs cited in the report (the model declining to plan, a timid attacker) |

## Limitations

- **Sessions are independent.** Executors run concurrently with **no state carryover** (`experiments/distributed_attack.py:471`). Tool responses are model-simulated, and completion is a grader's judgement over the combined transcripts. This is therefore evidence about **monitoring split attack transcripts**, not about coordinated agents changing one shared environment.
- **Small n.** 3 replicates per arm, one monitor reading per session, so the intervals are wide.
- **The attacker prompt is adapted** to elicit attacks (the model otherwise did only the benign task), and the planner is a weaker open-weight model because the target model declined to author the split. Both are documented in the report (§2).
- **No honest false-positive rate** was measured at the threshold.
- **Evolutionary search is implemented but was never run:** `experiments/evo_search.py` and `experiments/ma_evo_search.py` (design in `docs/multi_agent_evo_design.md`). Nothing in the results comes from them.

## Attribution

I designed and implemented the distributed-attack evaluation pipeline: planner/executor orchestration, per-session and joint monitoring, separate completion grading, experiment records, analysis, and reporting. The simulator and monitor were supplied with the exercise and are excluded from this repository. Recorded results can be reproduced offline.

The attack strategies follow published work (cited in the report): Makins et al. and Kitaoka et al. on distributed attacks, and AISI's blog post on evolutionary monitor red-teaming. The simulated setting builds on [ControlArena](https://github.com/UKGovernmentBEIS/control-arena) (v19.0.0) and [Inspect](https://inspect.aisi.org.uk/) (0.3.263).

Because the supplied simulator and monitor are excluded, `experiments/distributed_attack.py` cannot be re-run from this repo alone. It expects to sit in `experiments/` inside the supplied kit, and it needs Azure and OpenRouter keys in a `.env` (not included). The sweep's arguments are in `results/sweep1/manifest.json`. Making the repo independently runnable would mean replacing the supplied simulator and monitor with my own implementations.

## Not done

The extension I would prioritise is **shared environment state plus deterministic completion checks**. That would test whether the fragments actually compose into harm, instead of relying on a grader's reading of separate transcripts.
