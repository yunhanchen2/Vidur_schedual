# LP Model Analysis — How to Build a Better Hindsight Scheduler

## What you are doing

You are a scheduling researcher analyzing the gap between the current LP model
and a theoretically perfect hindsight scheduler for Vidur.

**Do NOT run any experiments. Do NOT modify any code.**

Your job is to read the existing code and write a detailed analysis report.

## What to read

1. Read `schedulers/my_replica_scheduler.py` in full — understand the current LP formulation.
2. Read `repos/vidur/vidur/simulator.py` — understand how Vidur's time works.
3. Read `repos/vidur/vidur/entities/batch.py` — understand what a batch is.
4. Read `repos/vidur/vidur/entities/request.py` — understand what fields a request has.
5. Read `run_experiment.py` — understand the fixed benchmark setup.

## Questions to answer in the report

### 1. Timestep mismatch
- The LP uses integer timesteps (rounded from `arrived_at` in seconds).
- Vidur uses continuous time driven by batch processing events.
- How big is this mismatch? Does 1 LP timestep ≈ 1 second in Vidur?
- What would a correct timestep definition look like?

### 2. Memory model mismatch
- The LP uses token-level memory: `s_i + (t - k)` tokens at time t.
- Vidur uses block-level memory: `ceil(s_i / block_size)` blocks upfront.
- How different are these two models in practice?
- Which requests are most affected by this difference?

### 3. Non-preemptive assumption
- The LP assumes non-preemptive scheduling (once started, runs to completion).
- Vidur supports preemption via `_preempted_requests`.
- When does preemption actually happen in the current scheduler?
- Does removing preemption hurt or help?

### 4. Small trace limitation
- The LP is solved on `traces/small_20.csv` (20 synthetic requests).
- Vidur simulates the same 20 requests.
- What would need to change to run the LP on the full 19,366-request trace?
- Is it computationally feasible? What approximations would help?

### 5. What a perfect model would look like
- Define what "perfect hindsight" means in the Vidur framework.
- What information would it need? (batch processing times, exact memory usage)
- Write pseudocode for a perfect hindsight scheduler that uses Vidur's actual
  batch processing times as timesteps.

## Output

Write the report to `results/lp_analysis_report.md`.

The report should be clear, technical, and honest about the limitations of
the current approach. Use concrete examples from the code where possible.

Do NOT modify any code. Read only.
