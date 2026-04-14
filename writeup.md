# Technical Writeup: Hindsight-Optimal LLM Inference Scheduler

## 1. Overview

This system implements an LLM inference replica scheduler inside the [Vidur](https://github.com/microsoft/vidur) discrete-event simulator. The scheduler combines two components:

1. **Hindsight Integer Program (IP)** — an offline oracle solved at initialization, based on Section 3 of *"Online Scheduling for LLM Inference with KV Cache Constraints"* (arXiv:2502.07115). It computes the globally optimal start times for a known set of requests, given full future knowledge.

2. **Online Batching Policy** — a three-pass greedy policy that runs at each scheduling event. It uses IP-derived start times as priority keys when available, and falls back to Shortest-Job-First (SJF) for requests not covered by the IP.

The composite score optimized is:

```
score = 0.5 · mean_e2e + 0.3 · p95_e2e + 0.2 · mean_ttft      (lower is better)
```

All metrics are in seconds; the baseline Sarathi chunked-prefill scheduler scores **173.18**; the current best scores **57.33** (−66.9%).

---

## 2. System Model and Assumptions

### 2.1 Hardware Model

The simulation targets a **single replica** of **Llama-2-7b-hf** on an **NVIDIA A100** GPU. No actual GPU is used; Vidur models execution times via pre-trained sklearn regressors (linear regression or random forest) fitted on real A100 profiling data.

- **KV-cache**: managed as a fixed pool of `num_blocks` blocks, each of size `block_size = 16` tokens. Total capacity M = `num_blocks × block_size` tokens (≈ 32 768 tokens for this hardware profile).
- **Pipeline stages**: 1 (no pipeline parallelism).
- **Tensor parallelism**: degree 1.

### 2.2 Request Model

Each request $i$ is characterized by three scalar fields drawn from a trace CSV:

| Field | Symbol | Meaning |
|---|---|---|
| `arrived_at` | $a_i$ | Arrival time (seconds, float) |
| `num_prefill_tokens` | $s_i$ | Prompt length (tokens) |
| `num_decode_tokens` | $o_i$ | Response length (tokens) |

**Key assumption (from the paper):** once a request begins processing at discrete time $k$, it occupies KV-cache memory for exactly $o_i$ time steps before it completes. The memory footprint at time $t > k$ is:

$$m_i(t, k) = s_i + (t - k) \quad \text{tokens}$$

This captures prompt tokens stored upfront ($s_i$) plus the $t - k$ decode tokens accumulated since start. The request is active during the half-open interval $[k,\; k + o_i)$.

**Discrete time:** the IP operates in integer time steps. Arrival times are rounded to the nearest integer from the `arrived_at` field.

**No preemption in the IP:** once a request starts at time $k$, it runs uninterrupted to completion at $k + o_i$. Preemption only occurs in the *online* policy (Section 4).

### 2.3 Trace

The hindsight IP is solved on **`traces/small_20.csv`**: 20 synthetic requests with $a_i \in [0, 30]$, $s_i \in [80, 400]$, $o_i \in [12, 30]$. The table below gives all parameters:

| $i$ | $a_i$ | $s_i$ | $o_i$ | $s_i + o_i$ |
|-----|--------|--------|--------|-------------|
| 0  | 0      | 200    | 20     | 220         |
| 1  | 2      | 100    | 15     | 115         |
| 2  | 3      | 300    | 25     | 325         |
| 3  | 5      | 150    | 18     | 168         |
| 4  | 7      | 80     | 12     | 92          |
| 5  | 8      | 250    | 22     | 272         |
| 6  | 10     | 120    | 16     | 136         |
| 7  | 11     | 400    | 30     | 430         |
| 8  | 13     | 90     | 14     | 104         |
| 9  | 14     | 180    | 20     | 200         |
| 10 | 15     | 220    | 18     | 238         |
| 11 | 17     | 130    | 16     | 146         |
| 12 | 18     | 350    | 28     | 378         |
| 13 | 20     | 160    | 20     | 180         |
| 14 | 21     | 110    | 14     | 124         |
| 15 | 23     | 280    | 24     | 304         |
| 16 | 24     | 170    | 18     | 188         |
| 17 | 26     | 200    | 22     | 222         |
| 18 | 28     | 140    | 16     | 156         |
| 19 | 30     | 300    | 25     | 325         |

$\sum o_i = 413$, so $\bar{T} = 30 + 413 + 1 = 444$.

---

## 3. Hindsight Integer Program

The IP is formulated exactly as in Section 3 of arXiv:2502.07115, with no modifications.

### 3.1 Sets and Parameters

| Symbol | Definition |
|--------|-----------|
| $[n] = \{0,\ldots,n{-}1\}$ | Set of requests ($n = 20$) |
| $[\bar{T}] = \{0,\ldots,\bar{T}{-}1\}$ | Discrete time horizon |
| $\bar{T}$ | Upper bound: $\max_i a_i + \sum_i o_i + 1 = 444$ |
| $a_i$ | Arrival time of request $i$ (integer) |
| $s_i$ | Prompt size in tokens |
| $o_i$ | Response length in tokens |
| $M$ | KV-cache capacity in tokens |

### 3.2 Decision Variable

$$x_{i,t} \in \{0, 1\}, \quad \forall\, i \in [n],\; t \in \{a_i, \ldots, \bar{T}-1\}$$

$x_{i,t} = 1$ if and only if request $i$ begins processing at time step $t$.

Total variables: $\sum_{i=0}^{n-1}(\bar{T} - a_i) \approx 8{,}185$ binary variables.

### 3.3 Objective Function

Minimize total end-to-end latency across all requests:

$$\min \sum_{i \in [n]} \left( \sum_{t=a_i}^{\bar{T}-1} t \cdot x_{i,t} \;\;+\;\; o_i - a_i \right)$$

Since $o_i - a_i$ are constants, this is equivalent to:

$$\min \sum_{i \in [n]} \sum_{t=a_i}^{\bar{T}-1} t \cdot x_{i,t} \tag{1}$$

The end-to-end latency of request $i$ is $(t^*_i + o_i) - a_i$, where $t^*_i$ is its start time. Minimizing the sum of $t \cdot x_{i,t}$ minimizes the sum of start times, which minimizes total e2e latency.

### 3.4 Constraints

**Constraint (2) — Each request is scheduled exactly once:**

$$\sum_{t=a_i}^{\bar{T}-1} x_{i,t} = 1, \qquad \forall\, i \in [n] \tag{2}$$

This also enforces causality: $x_{i,t} = 0$ for $t < a_i$ (not created as variables).

**Constraint (3) — KV-cache capacity at every time step:**

$$\sum_{i=1}^{n} \sum_{k=\max(a_i,\; t - o_i)}^{t-1} (s_i + t - k) \cdot x_{i,k} \;\leq\; M, \qquad \forall\, t \in [\bar{T}] \tag{3}$$

*Derivation:* at time $t$, request $i$ is active if it started at some $k \leq t-1$ and has not yet completed, i.e., $k + o_i > t$, so $k > t - o_i$. Combined with $k \geq a_i$, the lower bound is $k \geq \max(a_i, t - o_i)$. Its memory footprint at $t$ is $s_i + (t - k)$ tokens (prompt plus decode tokens generated so far). Summing over all active requests must not exceed $M$.

Total memory constraints: $\bar{T} = 444$, each with up to $n \cdot \max_i o_i = 20 \times 30 = 600$ terms. Actual fill: ~156,445 nonzero entries across all memory constraints.

**Constraint (4) — Binary integrality:**

$$x_{i,t} \in \{0, 1\}, \qquad \forall\, i \in [n],\; t \in \{a_i, \ldots, \bar{T}-1\} \tag{4}$$

### 3.5 Complete Formulation (compact)

$$\begin{aligned}
\min \quad & \sum_{i,\, t \geq a_i} t \cdot x_{i,t} \\
\text{s.t.} \quad
& \sum_{t \geq a_i} x_{i,t} = 1 && \forall\, i \in [n] \\
& \sum_{i} \sum_{k=\max(a_i,\, t-o_i)}^{t-1} (s_i + t - k)\, x_{i,k} \leq M && \forall\, t \in [\bar{T}] \\
& x_{i,t} \in \{0,1\} && \forall\, i,\, t \geq a_i
\end{aligned}$$

### 3.6 Problem Scale

| Quantity | Value |
|----------|-------|
| Binary variables | 8,185 |
| Scheduling constraints (Eq. 2) | 20 |
| Memory constraints (Eq. 3) | 444 |
| Total constraint matrix nonzeros | 164,647 |
| Solver | HiGHS 1.13.1 (via `highspy`) |
| Build time (PuLP) | ~0.35 s |
| Solve time (M = 32,768) | < 1 s (non-binding → trivial) |
| Solve time (M = 500) | ~30 s to first feasible; ~22% gap at 30 s |

---

## 4. Online Scheduling Policy

The IP provides an offline oracle: $t^*_i$ = optimal start time for request $i$. At runtime, `_get_next_batch()` uses a three-pass greedy policy.

### 4.1 State

| Variable | Type | Description |
|----------|------|-------------|
| `_request_queue` | `list[Request]` | Waiting requests not yet admitted (base class) |
| `_preempted_requests` | `list[Request]` | In-progress requests paused between batches |
| `_ip_schedule` | `dict` | $(a_i, s_i, o_i) \mapsto t^*_i$ from IP solution |
| `_ip_priority` | `dict` | `request.id` mapped to $t^*_i$ (populated on arrival) |
| `_allocation_map` | `dict` | `request.id` mapped to allocated KV-cache blocks |
| `_num_allocated_blocks` | `int` | Total allocated blocks |

### 4.2 Memory Accounting (Online)

Unlike the IP (token-level), the online policy uses **block-level** KV-cache accounting:

- **New request**: requires $\lceil s_i / B \rceil$ blocks upfront, where $B$ = `block_size` = 16.
- **Decode step**: allocates 1 additional block when the current block overflows.
- **Watermark**: `_can_allocate_request` enforces a safety margin of `watermark_blocks` free blocks to prevent OOM.

This is a coarser model than the IP's per-token accounting, but maps directly to GPU memory management.

### 4.3 Three-Pass Batch Construction

Called each scheduling event; returns a `Batch(replica_id, requests, num_tokens)` or `None`.

---

**Pass 1 — Resume preempted decode requests**

```
Sort _preempted_requests by (num_decode_tokens - num_processed_tokens) ascending
  → nearest-to-completion first
For each preempted request r (up to _max_micro_batch_size):
  If r.is_prefill_complete:
    Compute next_tokens = 1  (decode step)
    While not _can_allocate_request(r):
      Evict tail of _preempted_requests (LIFO): restart + free + prepend to queue
    Allocate + add to batch
  Else:
    Defer to running_prefills list (handled in Pass 2)
```

Preempted requests have highest priority. Sorting by remaining decode work (nearest-to-completion first) minimizes the number of requests that hold KV-cache memory simultaneously.

---

**Pass 2 — Continue partial prefills**

```
For each r in running_prefills:
  next_tokens = min(remaining_prefill, chunk_size - num_batch_tokens)
  Add to batch if budget > 0
```

Partial prefills (chunked across multiple batches) are continued with whatever token budget remains after decode requests.

---

**Pass 3 — Admit new requests**

```
Sort _request_queue by (_ip_priority[r.id], r.num_prefill_tokens):
  → IP-optimal order for matched requests; SJF fallback otherwise
While queue non-empty and constraints not exceeded:
  Check: allocation_map size < batch_size_cap
  Check: batch size < _max_micro_batch_size
  Check: _can_allocate_request(front of queue)
  Check: token budget > 0
  Pop front, allocate, add to batch
```

The sort key is a two-tuple: `(ip_priority, num_prefill_tokens)`. For requests in `small_20.csv`, `ip_priority` is set to the IP-optimal start time $t^*_i$. For all other requests, `ip_priority = inf`, falling through to SJF ordering by `num_prefill_tokens`.

**Admission limits** (`chunk_size = 512`, `batch_size_cap = 128`):
- At most `batch_size_cap` total requests in-flight (across all batches).
- At most `_max_micro_batch_size = batch_size_cap // num_stages` requests per batch.
- At most `chunk_size` prefill tokens per batch (chunked prefill, Sarathi-style).

---

## 5. Experimental Results

All experiments run on `traces/splitwise_conv.csv` (19,366 requests) with the hardware and model fixed.

| Run ID | Score | mean_e2e (s) | p95_e2e (s) | mean_ttft (s) | Status | Description |
|--------|-------|-------------|------------|--------------|--------|-------------|
| baseline | 173.18 | 137.13 | 266.27 | 123.67 | keep | Sarathi chunked-prefill, FIFO admission |
| chunk256 | 469.88 | 396.33 | 647.14 | 387.86 | discard | chunk_size=256 — much worse |
| **sjf_admit** | **57.49** | **66.46** | **45.69** | **52.79** | **keep** | **SJF admission** |
| sjf_decodefirst | 57.49 | 66.46 | 45.69 | 52.79 | discard | Decode-first (no effect; preempted list empty at Pass 3) |
| sjf_strict_decode | 57.49 | 66.46 | 45.69 | 52.79 | discard | Strict decode-first (same reason) |
| sjf_admit1 | 58.13 | 67.24 | 45.92 | 53.69 | discard | Admit ≤1 new request per batch |
| sjf_evict_largest | 57.77 | 66.58 | 46.32 | 52.91 | discard | Evict largest-memory decode first |
| sjf_starvation | 174.41 | 137.32 | 269.89 | 123.91 | discard | Starvation guard reverted to near-FIFO |
| **sjf_nearest_complete** | **57.33** | **66.28** | **45.57** | **52.61** | **keep** | SJF + nearest-to-completion in Pass 1 |
| sjf_all_passes | 57.33 | 66.28 | 45.57 | 52.61 | discard | Pass 2 sort — no effect |
| ip_sjf | 57.33 | 66.28 | 45.57 | 52.61 | keep | IP oracle + SJF fallback (current) |

**Best score: 57.33** — improvement of **66.9%** over baseline.

### 5.1 Key Finding: SJF Dominates

The dominant improvement came from switching admission order from FIFO to **Shortest-Job-First** (sort by `num_prefill_tokens`). This reduced mean_e2e from 137s to 66s. The mechanism: short requests no longer queue behind long prefills, so their time-to-first-token drops sharply, reducing both mean_ttft and mean_e2e.

The IP oracle on `small_20.csv` does not improve the score on the full 19,366-request trace because:
1. None of the production trace requests match `(a_i, s_i, o_i)` tuples in `small_20.csv`.
2. All matched requests fall back to SJF, which is already optimal for this workload given the constraints.

When run on `small_20.csv` directly (`run_small.py`), the IP provides the admission order; the simulator scores **0.160** (mean_e2e = 0.168 s, mean_ttft = 0.018 s).

---

## 6. IP Solver Details

**Toolchain:** PuLP 3.3.0 (modelling layer) + HiGHS 1.13.1 via `highspy` Python binding.

**Model construction** (`_solve_hindsight_ip`):
1. Read `small_20.csv`, extract $(a_i, s_i, o_i)$.
2. Compute $\bar{T} = \max_i a_i + \sum_i o_i + 1$.
3. Build binary variable dict `x[(i,t)]` for all valid $(i,t)$.
4. Add objective (Eq. 1), scheduling constraints (Eq. 2), memory constraints (Eq. 3).
5. Call `pulp.HiGHS(msg=False)` solver.
6. Extract $t^*_i$ from solution and store in `_ip_schedule`.

**Matching at runtime:** when `add_request(r)` is called, the tuple `(r.arrived_at, r.num_prefill_tokens, r.num_decode_tokens)` is looked up in `_ip_schedule`. If found, `_ip_priority[r.id]` is set to $t^*_i$; otherwise the request is unregistered and falls back to SJF in Pass 3.

**M = 32,768 (production):** memory constraint (Eq. 3) is entirely non-binding. All 20 requests get $t^*_i = a_i$ (zero wait), which is trivially optimal when memory is abundant.

**M = 500 (experimental):** constraint (3) becomes binding. HiGHS finds a feasible solution in ~4 s but requires ~30 s to close the optimality gap to ~22%. This reflects the hardness of MIP branch-and-bound when memory tightly couples request schedules.
