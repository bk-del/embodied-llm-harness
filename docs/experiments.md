# Evidence and version history

| Historical method | Actions to success | Rejected | Source |
| --- | ---: | ---: | --- |
| Assisted polar | 24 | 0 | Local terminal trace, two clips |
| Adaptive-resolution map | 35 | 8 | Prior experiment notes supplied by the author |
| Experience graph | 41 | 6 | Same notes |

The author reported two autonomous successes in 16 exploratory runs on a mix
of methods. Both successes shared one seed. These results establish no ranking
across worlds. The current graph and grid have no measured success rate.

The [24-step trace](../experiments/assisted-24.jsonl) preserves requested
actions and validator outcomes from run `20261104T234933Z-e74ed80e` using
GPT-5.4-mini. The seed and exact source revision are unconfirmed. The trace
cannot reproduce the world by itself. Other logged successes took 81, 64
and 107 steps. The log includes interrupted runs.

## Recoverable source

- `baseline/assisted-polar-v1` freezes the working controller before extraction.
- `archive/experience-graph-first` points to the first graph implementation
  at `11b2660`. Its relationship to the 41-step run is unknown.
- The old evidence-grid worktree was missing and its index matched its base.
  No verified adaptive-grid snapshot was available.

Inspect an archived version without changing your current checkout.

```sh
git worktree add --detach ../arm-polar baseline/assisted-polar-v1
git worktree add --detach ../arm-graph archive/experience-graph-first
```

Earlier trials included wall and frontier summaries, occupancy grids, ASCII
and image maps, symbolic representations, relative coordinates, notebooks,
movement prediction, failed-action records, target commitment and multi-turn
history. Controllers that chose moves belong in the assisted comparison.

For new comparisons record the commit alongside the JSONL, repeat the same
seeds and budgets, and report success counts per strategy. Report failures,
call limits and model errors separately. Compare steps on matched successes.
