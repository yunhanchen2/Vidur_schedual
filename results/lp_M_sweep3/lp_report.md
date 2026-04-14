# LP Hindsight Scheduler — M Sweep Report (Tight M Values)

## Results Table

| M value | score   | mean_e2e_s | p95_e2e_s | mean_ttft_s | status  |
|---------|---------|------------|-----------|-------------|---------|
| 550     | —       | —          | —         | —           | TIMEOUT |
| 600     | —       | —          | —         | —           | TIMEOUT |
| 700     | —       | —          | —         | —           | TIMEOUT |
| 800     | —       | —          | —         | —           | TIMEOUT |

## Best M Value

No M value in this sweep produced a result — all four timed out.

## Why All Runs Timed Out

The hindsight IP is a **binary integer program** with:
- n = 20 requests
- T̄ = max(arrivals) + sum(decode_tokens) + 1 = 30 + 393 + 1 = **424 time steps**
- ~8,000–8,500 binary decision variables x[i,t]
- ~424 memory-capacity constraints (Constraint 3), each potentially coupling all 20 requests

When M is large (≥ 2000), the capacity constraints are never binding — HiGHS trivially solves the LP relaxation and the IP is solved optimally in seconds.

When M ≤ 800, the capacity constraint is **genuinely binding**: multiple requests with large prompts (up to 400 tokens) cannot run simultaneously. The largest single prefill is 400 tokens; any two large requests running concurrently quickly exceed 800 tokens combined (e.g., 400 + 300 + growing decode terms). HiGHS must explore an enormous branch-and-bound tree to find a feasible optimal schedule, and ran for >60 minutes without completing even for M=550.

The solver (`pulp.HiGHS(msg=False)`) has no time limit configured, so it simply runs until memory or patience runs out.

## Analysis: Effect of Memory Constraint Tightness

From prior sweeps (M = 2000–4000, session `lp_M_sweep` and `lp_M_sweep2`):
- All produced **score = 0.154084** — constraint non-binding, unconstrained optimum.

From this sweep (M = 550–800):
- All **timed out** — the constraint is binding and the binary IP is computationally intractable without a solver time limit.

There is a **phase transition** somewhere between M=800 and M=2000 where the constraint goes from binding to non-binding. Crossing that boundary makes the IP go from intractable to trivial.

## Comparison to SJF Baseline (score = 57.33)

No comparison is possible for this sweep since no runs completed. The SJF baseline of 57.33 is on the full 19,366-request dataset; the LP results from prior sweeps (0.154) are on the 20-request `small_20.csv` trace — not directly comparable.

## Conclusion

**Is the LP oracle useful?**

- **In the non-binding regime** (M ≥ 2000 for this trace): the oracle runs quickly but provides no discriminating signal — every M value yields identical scores.
- **In the binding regime** (M ≤ 800 for this trace): the oracle would provide meaningful scheduling guidance, but the binary IP is computationally intractable at this scale (~8500 variables, ~424 constraints) without a solver time limit or LP relaxation.

**Practical recommendation**: To make the LP oracle useful under tight memory constraints, either:
1. Add a solver time limit (e.g., `timeLimit=60`) and use the best-found solution, or
2. Solve the LP relaxation (drop the binary constraint) as a proxy for the integer optimum.
