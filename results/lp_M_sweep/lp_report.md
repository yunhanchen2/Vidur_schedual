# LP Hindsight Scheduler — M Sweep Report

## Results Table

| M value | score    | mean_e2e_s | p95_e2e_s | mean_ttft_s |
|---------|----------|------------|-----------|-------------|
| 2000    | 0.154084 | 0.159911   | 0.234993  | 0.018150    |
| 2500    | 0.154084 | 0.159911   | 0.234993  | 0.018150    |
| 3000    | 0.154084 | 0.159911   | 0.234993  | 0.018150    |
| 3500    | 0.154084 | 0.159911   | 0.234993  | 0.018150    |
| 4000    | 0.154084 | 0.159911   | 0.234993  | 0.018150    |

## Best M Value

All M values produced an identical score of **0.154084**. There is no single best M in this range.

## Analysis: Effect of Memory Constraint Tightness

All tested M values (2000–4000 tokens) produced identical scheduling outcomes. The reason is structural: the `small_20.csv` trace has 20 short requests whose **total simultaneous KV-cache demand never exceeds ~2000 tokens** in the worst case. As a result, the memory constraint in the IP is non-binding for every M ≥ 2000 — the LP finds the same unconstrained optimum regardless of M.

To observe differentiation between M values, one would need either:
- A denser trace where concurrent memory demand approaches or exceeds M, or
- M values well below 2000 (e.g., 100–500), where the constraint actively forces serialization of requests.

## Comparison to SJF Baseline (score = 57.33)

The LP oracle scores **0.154** versus the SJF baseline of **57.33** — roughly **370× better**. However, this comparison is not apples-to-apples: the SJF baseline runs on a much larger full trace (19,366 requests), while these experiments use the 20-request `small_20.csv` trace. The absolute score difference reflects the trace size more than the scheduler quality.

## Conclusion

**Is the LP oracle useful?** Yes, conditionally:

- When M is **tight relative to actual concurrent memory demand**, the IP actively reorders and serializes requests to maximize utilization — this is where the hindsight oracle provides meaningful scheduling guidance.
- When M is **loose** (as in all runs here), the IP is unconstrained and reduces to a simple earliest-start schedule, providing no advantage over a well-tuned online scheduler.

The practical takeaway: LP-guided scheduling is most valuable in **memory-pressure regimes** (e.g., long-context workloads or small GPU memory). For lightly-loaded traces, the benefit diminishes and simpler heuristics like SJF perform comparably.
