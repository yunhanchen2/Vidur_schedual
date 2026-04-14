# LP Model Analysis: Gap Between Hindsight IP and a Perfect Vidur Scheduler

**Date:** 2026-03-24
**Context:** `schedulers/my_replica_scheduler.py` implements the hindsight IP from arXiv:2502.07115,
applied to `traces/small_20.csv`. This report identifies the structural mismatches between the IP
formulation and the Vidur simulation engine.

---

## 1. Timestep Mismatch

### What the LP assumes

The LP discretizes time into integer steps. Arrival times are rounded:

```python
arrivals = [int(round(float(df.loc[i, "arrived_at"]))) for i in range(n)]
```

For `small_20.csv`, `arrived_at` values are already integers (0, 2, 3, 5, …, 30 seconds), so no
rounding error occurs here. The LP horizon is:

```
T_bar = max(arrivals) + sum(o_i) + 1 = 30 + 393 + 1 = 424 steps
```

The implicit assumption is **1 LP timestep = 1 second of wall time** and that each decode step
takes exactly 1 timestep (i.e., a request with `o_i=20` decode tokens occupies the cache for 20
timesteps = 20 seconds after starting).

### What Vidur actually does

Vidur uses **continuous float time** in real seconds. The simulator clock is a float (`self._time = 0`)
driven by a priority-queue of events (`heapq`). The sequence is:

1. `ReplicaScheduleEvent` fires at time `t` → scheduler builds a batch.
2. `BatchStageArrivalEvent` fires at time `t` → batch enters the GPU stage.
3. `BatchStageEndEvent` fires at time `t + exec_time` → batch completes.
4. `BatchEndEvent` fires → `on_batch_end` is called, next `ReplicaScheduleEvent` is queued at the
   same time.

The duration of each batch step is predicted by `LinearRegressionExecutionTimePredictorConfig` (or
`RandomForrest`), which uses measured A100 latencies for LLaMA-2-7B. On an A100, a decode step for a
small batch of a few requests completes in **~5–15 ms** (0.005–0.015 s).

### Magnitude of the mismatch

| Quantity | LP | Vidur |
|---|---|---|
| Time granularity | 1 integer step | float seconds |
| Duration of 1 decode token | 1 step ≈ 1 s | ~5–15 ms (0.01 s) |
| Duration of 20 decode tokens | 20 steps = 20 s | ~100–300 ms |
| Mismatch factor | — | ~70–200× |

The LP assumes a request with `o_i=20` holds cache for **20 seconds**. Vidur completes those 20
decode steps in roughly **100–300 ms**. This means the LP vastly overestimates cache pressure
duration and spreads the schedule out far more conservatively than necessary.

### What a correct timestep would look like

A correct timestep definition would be the **batch execution time** as predicted by Vidur's
execution-time predictor — a floating-point number in the range [0.001 s, 0.1 s] per batch step.
The LP horizon would then be `T_bar = (number of batch steps to complete all requests)`, which for
20 small requests is on the order of 100–500 batch steps, each lasting ~10 ms, for a total of ~1–5 s
of simulated time (plus idle time waiting for requests to arrive at their scheduled `arrived_at`
times). The integer assumption would need to be abandoned in favor of continuous-time scheduling.

---

## 2. Memory Model Mismatch

### What the LP assumes

Constraint (3) tracks token-level memory. At time `t`, if request `i` started at time `k`, it
occupies:

```
s_i + (t - k)  tokens
```

This is the prompt (`s_i`) plus the number of decode tokens generated so far (`t - k`). The bound
is `M = 500` tokens (hardcoded: `M = 500 + self._lp_slack`).

### What Vidur actually does

Vidur uses **paged KV-cache** with `block_size=16`. Memory is allocated in whole blocks:

- **At prefill start** (`_allocate_request` for a new request):
  ```python
  num_required_blocks = ceil(request.num_prefill_tokens / self._config.block_size)
  self.allocate(request.id, num_required_blocks)
  ```
- **During decode** (each batch step):
  ```python
  num_tokens_reserved = self._allocation_map[request.id] * self._config.block_size
  num_tokens_required = max(0, request.num_processed_tokens - num_tokens_reserved)
  if num_tokens_required > 0:
      self.allocate(request.id, 1)  # one more block when current blocks overflow
  ```

The real memory in token-slots is:

```
ceil(s_i / 16) * 16  +  ceil(decode_tokens_so_far / 16) * 16  token-slots
```

### Block-rounding overhead for each request

| Request | `s_i` | LP tokens | Vidur blocks | Vidur token-slots | Overhead |
|---------|--------|-----------|--------------|-------------------|----------|
| req 0 | 200 | 200 | 13 | 208 | +4.0% |
| req 1 | 100 | 100 | 7 | 112 | +12.0% |
| req 2 | 300 | 300 | 19 | 304 | +1.3% |
| req 3 | 150 | 150 | 10 | 160 | +6.7% |
| req 4 | 80 | 80 | 5 | 80 | 0% |
| req 5 | 250 | 250 | 16 | 256 | +2.4% |
| req 7 | 400 | 400 | 25 | 400 | 0% |
| req 8 | 90 | 90 | 6 | 96 | +6.7% |

Overhead ranges from 0% (multiples of 16) to +12% (`s_i = 100`). The LP consistently
underestimates actual memory usage.

### The M=500 vs actual capacity problem

The actual `num_blocks` in Vidur is computed from GPU memory:

```python
self._max_blocks_per_sequence = max_tokens // block_size = 4096 // 16 = 256  # blocks per seq
self._config.num_blocks = 256 * memory_planner.get_max_request_slots()
```

`get_max_request_slots()` uses A100 80 GB minus LLaMA-2-7B parameters (~14 GB fp16) and
KV-cache memory per request (≈64 MB at max_tokens=4096). This yields roughly **30 concurrent
requests**, giving:

```
num_blocks ≈ 256 × 30 = 7,680 blocks  =  122,880 token-slots
```

The LP's `M=500` token capacity represents roughly **31 blocks**, which is **~247× smaller** than
the real KV cache. This means:

- **LP**: memory pressure is binding — the LP must carefully sequence requests to stay under M=500.
- **Vidur**: the real simulation can hold all 20 requests simultaneously (`sum(s_i)` = 3,380 tokens
  ≈ 212 blocks out of 7,680). No memory pressure exists.

The LP is solving a much harder, artificially constrained problem. Its carefully optimized schedule
is irrelevant to Vidur's actual resource situation. The `_ip_priority` assignments guide the
scheduler toward an order that was optimal only under a 500-token phantom constraint.

---

## 3. Non-preemptive Assumption

### What the LP assumes

The LP has no preemption. Once request `i` is assigned `x[i,k]=1` (starts at time `k`), it holds
`s_i + (t-k)` tokens at every subsequent time `t` until `t = k + o_i`. Preemption is
structurally impossible in the IP formulation.

### When preemption happens in Vidur

The scheduler supports preemption via the `restart()` mechanism, triggered in Pass 1 of
`_get_next_batch`:

```python
while not self._can_allocate_request(request):
    if self._preempted_requests:
        victim = self._preempted_requests.pop(-1)
        victim.restart()
        self.free(victim.id)
        self._request_queue = [victim] + self._request_queue
    else:
        request.restart()  # restart the request itself
        ...
```

`request.restart()` expands the prefill to include previously decoded tokens and resets
`num_processed_tokens=0` — the request is fully re-prefilled from scratch on next admission.
This is an expensive operation (KV cache is lost).

### When does preemption actually occur?

Preemption fires only when `_can_allocate_request` returns False:

```python
# For a decode-phase request: need at least 1 free block
return self._config.num_blocks - self._num_allocated_blocks >= 1
```

Given the real `num_blocks ≈ 7,680` and all 20 requests together requiring only ~212 blocks at
peak, **preemption almost certainly never occurs** on the 20-request small trace. The LP's
non-preemptive assumption happens to match reality for this trace — but for the wrong reason (it's
never tested because memory pressure never materializes).

### Does removing preemption hurt?

On the small trace: no observable impact. On a workload that actually saturates the KV cache
(e.g., the full 19,366-request trace at high concurrency), preemption is essential and the LP's
non-preemptive assumption would yield infeasible schedules.

---

## 4. Small Trace Limitation

### Current scale

`small_20.csv`: 20 requests, `arrived_at` ∈ [0, 30]s, sum decode tokens = 393.
- LP variables: 20 requests × 424 timesteps = **8,480 binary variables**
- Constraints: 424 memory + 20 scheduling = **444 constraints**
- Solve time: < 30 s (HiGHS with 30 s time limit).

### Full trace scale

`traces/splitwise_conv.csv`: 19,366 requests, `arrived_at` ∈ [0, 3,502]s, sum decode tokens = 4,088,665.

If the same LP formulation were applied:
- `T_bar = 3,502 + 4,088,665 + 1 = 4,092,168` timesteps
- LP variables: up to 19,366 × 4,092,168 ≈ **79 billion binary variables**
- This is completely infeasible — ILP solvers struggle past ~10 million variables.

Even the LP relaxation (continuous variables) would require storing and operating on a 79B-element
sparse matrix, which exceeds memory and practical solve time.

### What would need to change

1. **Rolling horizon**: Solve a sequence of small sub-problems, each covering a window of N seconds
   and K requests. Re-solve as new requests arrive. Window size K ≈ 50–100 keeps the LP tractable
   (50 × ~2,000 steps ≈ 100,000 variables).

2. **Coarser time discretization**: Use 10 s or 60 s timesteps instead of 1 s to reduce T_bar
   from 4M to 400K or 60K. Acceptable if decode-step granularity is not needed.

3. **Request sampling**: Solve on a representative sample (e.g., 100 requests per window) and
   extend the priority ordering heuristically to unsampled requests.

4. **Continuous relaxation**: Drop the binary constraint on `x[i,t]`, solve the LP relaxation, and
   round. This is much faster but may give fractional solutions that require rounding heuristics.

5. **Decomposition by arrival cohort**: Batch requests that arrive within the same small time
   window and solve a sub-IP for each cohort independently.

---

## 5. What a Perfect Hindsight Scheduler Would Look Like

### Definition of "perfect hindsight" in Vidur

A perfect hindsight scheduler has **complete foreknowledge** of:
- All request arrivals `(arrived_at, num_prefill_tokens, num_decode_tokens)` before simulation starts.
- The **actual batch execution time** for any candidate batch composition (from Vidur's execution
  time predictor — the same function called internally during simulation).
- The exact KV cache block usage: `ceil(s_i / block_size)` at prefill + 1 block per 16 decode
  tokens (the paged attention model).

### What information it needs

| Information | Source in Vidur |
|---|---|
| Request arrivals | `request.arrived_at`, `num_prefill_tokens`, `num_decode_tokens` |
| Batch execution time | `ExecutionTimePredictor.get_batch_execution_time(batch)` |
| KV cache block usage | `ceil(num_prefill_tokens / block_size)` + decode growth |
| Chunked prefill duration | Multiple batch steps for large prefills (capped at `chunk_size=512`) |
| Actual capacity | `num_blocks` from `MemoryPlanner` (~7,680 blocks for this setup) |

The current LP lacks all of these except request arrivals.

### Pseudocode for a perfect hindsight scheduler

```python
def perfect_hindsight(requests, predictor, num_blocks, block_size, chunk_size):
    """
    Enumerate the optimal batch sequence offline, then replay it.

    'requests' is fully known in advance.
    'predictor' is Vidur's execution time predictor.

    Time axis: real float seconds, not integer steps.
    Timestep k corresponds to the k-th batch execution.
    """

    # State at each batch step k:
    #   - current_time: float (real seconds)
    #   - allocated_blocks[req_id]: int (blocks held by each in-flight request)
    #   - prefill_cursor[req_id]: int (tokens processed so far)
    #   - decode_cursor[req_id]: int (decode tokens generated so far)

    # Optimal offline policy (exponential search, approximated by beam search):
    #
    #   At each step k, select a batch B_k ⊆ pending_requests such that:
    #     1. All requests in B_k arrived by current_time.
    #     2. sum(allocated_blocks_after_admission(r) for r in B_k) <= num_blocks.
    #     3. Batch completes as many decode tokens as possible (maximize throughput).
    #
    #   The execution time for batch B_k is:
    #     d_k = predictor.get_batch_execution_time(B_k)
    #            # This is a function of total tokens, prefill tokens, batch size.
    #
    #   Advance time:
    #     current_time += d_k
    #
    #   Update KV cache:
    #     for each request r in B_k:
    #       if r is completing a prefill chunk:
    #         allocated_blocks[r.id] = ceil(r.num_prefill_tokens / block_size)
    #       if r is in decode phase:
    #         if (decode_cursor[r.id] % block_size) == 0:
    #           allocated_blocks[r.id] += 1   # new block needed
    #       if r is completed:
    #         del allocated_blocks[r.id]

    # Objective: minimize sum_i (completion_time_i - arrived_at_i)

    # Key difference from current LP:
    #   - Timestep = real batch execution duration (ms), not 1 second.
    #   - Memory = blocks, not tokens.
    #   - Chunked prefill: large prefills take ceil(s_i/chunk_size) batch steps.
    #   - T_bar is determined by actual execution, not sum(o_i).
    #   - Capacity M = num_blocks (~7,680), not 500 tokens.
    pass
```

### Summary of gaps vs. current LP

| Dimension | Current LP | Perfect Hindsight |
|---|---|---|
| Timestep unit | 1 second (integer) | Batch execution time (~ms, float) |
| Memory model | Token-level, M=500 | Block-level, M≈7,680 blocks |
| Capacity accuracy | ~247× too small | Exact (from MemoryPlanner) |
| Decode step duration | 1 s per token | ~10 ms per batch step |
| Chunked prefill | Not modeled | Explicit: multi-step prefill |
| Preemption | Not modeled | Explicit cost via restart() |
| Time horizon T_bar | 424 (sum of o_i) | ~100–500 batch steps for 20 requests |
| Feasibility for full trace | Not feasible (79B variables) | Requires rolling horizon |

---

## Summary

The current LP formulation is a reasonable starting point but diverges from Vidur's reality in
three critical ways:

1. **Timescale**: The LP operates at 1-second granularity while Vidur batch steps take ~10 ms.
   This causes a ~100× overestimate of how long decode phases tie up the KV cache.

2. **Memory capacity**: `M=500` tokens is ~247× smaller than the real KV cache (~122,880
   token-slots for A100 + LLaMA-2-7B). The LP solves a memory-constrained problem that doesn't
   exist in simulation. The `_ip_priority` ordering it produces was optimal only under this
   phantom constraint.

3. **Memory granularity**: Block rounding adds 0–12% overhead that the LP doesn't model, further
   mis-calibrating the memory constraint.

The net effect is that the LP produces a priority ordering that is internally consistent but
solves the wrong problem. The small 20-request trace is too small and memory-unconstrained in
practice for the LP's guidance to matter. Larger gains would require rewriting the LP around
Vidur's actual time and memory model, or switching to a heuristic that uses Vidur's predictor
directly.
