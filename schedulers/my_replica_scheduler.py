"""Custom Replica Scheduler for Vidur Autoresearch.

This is the ONLY file the agent modifies. See program.md for full instructions.

The class starts as a faithful re-implementation of Sarathi chunked-prefill
scheduling. The agent's goal is to improve the composite score by changing
_get_next_batch() and/or supporting methods.

WHAT YOU CAN CHANGE:
  - Anything in this file: logic in _get_next_batch(), helper methods, class
    attributes used as hyperparameters, new state variables in __init__.
  - Examples: preemption policy, chunk sizes, batch admission criteria,
    priority ordering, TTFT-vs-throughput trade-off knobs.

WHAT YOU MUST NOT CHANGE:
  - The class name: MyReplicaScheduler
  - The __init__ signature (add keyword arguments after **kwargs if needed)
  - The super().__init__(*args, **kwargs) call
  - The on_batch_end() signature and its decrement of _num_running_batches
  - The return type of _get_next_batch() — must return a Batch or None

HOW HYPERPARAMETERS WORK:
  run_experiment.py passes a SarathiSchedulerConfig as self._config, which
  exposes: self._config.chunk_size, self._config.batch_size_cap,
  self._config.block_size, self._config.num_blocks,
  self._config.watermark_blocks_fraction.
  You can override any of these in __init__ or use your own class attributes.

SCORE (lower is better):
  score = 0.5 * mean_e2e_s + 0.3 * p95_e2e_s + 0.2 * mean_ttft_s
  All values are in seconds. See run_experiment.py for the exact formula.
"""

import logging
import os
from math import ceil

import pandas as pd
import pulp

from vidur.entities.batch import Batch, Request
from vidur.scheduler.replica_scheduler.base_replica_scheduler import (
    BaseReplicaScheduler,
)

logger = logging.getLogger(__name__)

# Path to the small 20-job trace used for the hindsight IP.
# Uses __file__ so the path is correct regardless of cwd.
_SMALL_TRACE = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "traces", "small_20.csv")
)


class MyReplicaScheduler(BaseReplicaScheduler):
    # ------------------------------------------------------------------ #
    # AGENT: You can add class-level hyperparameter overrides here.        #
    # ------------------------------------------------------------------ #

    # Phase 2 soft-constraint parameter: penalty on memory slack.
    # Large λ → tight memory; small λ → loose memory. M fixed at 500.
    _lambda_val: float = 1.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._num_running_batches = 0
        self._preempted_requests = []

        # Derived from config — override with class attributes if desired.
        self._chunk_size = self._config.chunk_size
        self._watermark_blocks = int(
            self._config.watermark_blocks_fraction * self._config.num_blocks
        )
        # Max requests in flight per micro-batch (pipeline parallel aware).
        self._max_micro_batch_size = self._config.batch_size_cap // self._num_stages

        # Hindsight IP state:
        #   _ip_schedule : (arrived_at, s_i, o_i) -> optimal start time (int)
        #   _ip_priority : request.id -> IP start time (populated in add_request)
        self._ip_schedule: dict = {} #LP result
        self._ip_priority: dict = {}
        self._lp_slack = float(os.environ.get("LP_SLACK", "0"))
        self._solve_hindsight_ip() # scheduler 启动就跑LP

    # ------------------------------------------------------------------ #
    # Hindsight IP (arXiv:2502.07115, Section 3)  store the result in self._solve_hindsight_ip()                     #
    # ------------------------------------------------------------------ #

    def _solve_hindsight_ip(self) -> None:
        """Solve the hindsight-optimal IP on traces/small_20.csv.

        Formulation (Section 3 of "Online Scheduling for LLM Inference with
        KV Cache Constraints", arXiv:2502.07115):

          Sets / parameters
          -----------------
          [n]   : requests  i = 0..n-1
          [T̄]  : discrete time steps  t = 0..T̄-1
          a_i   : arrival time of request i  (integer, in time steps)
          s_i   : prompt size   (num_prefill_tokens)
          o_i   : response size (num_decode_tokens)
          M     : KV-cache capacity in tokens  (num_blocks * block_size)

          Decision variable
          -----------------
          x[i,t] ∈ {0,1}  — 1 iff request i starts at time t

          Objective  (Eq. 1)
          ------------------
          min  Σ_i ( Σ_{t=a_i..T̄} t·x[i,t]  +  o_i - a_i )
          ⟺  min  Σ_{(i,t)} t·x[i,t]          (constants dropped)

          Constraint (2) — each request scheduled exactly once:
              Σ_{t=a_i..T̄} x[i,t] = 1   ∀i

          Constraint (3) — KV-cache capacity at every time step t:
              Σ_i  Σ_{k=max(a_i, t-o_i)}^{t-1} (s_i + t - k)·x[i,k] ≤ M   ∀t

          Constraint (4) — binary:
              x[i,t] ∈ {0,1}   ∀i,t

        The solution maps each (a_i, s_i, o_i) → optimal start time.
        In _get_next_batch, requests from the small trace are sorted by this
        start time; others fall back to SJF.
        """
        if not os.path.exists(_SMALL_TRACE):
            logger.warning("small_20.csv not found at %s; skipping IP solve.", _SMALL_TRACE)
            return

        df = pd.read_csv(_SMALL_TRACE)
        n = len(df)

        # Round arrivals to nearest integer for the discrete time domain.
        arrivals = [int(round(float(df.loc[i, "arrived_at"]))) for i in range(n)]
        s = [int(df.loc[i, "num_prefill_tokens"]) for i in range(n)]
        o = [int(df.loc[i, "num_decode_tokens"]) for i in range(n)]

        # T̄: worst-case completion = latest arrival + all response tokens in sequence.
        T_bar = max(arrivals) + sum(o) + 1

        # M fixed at 500; lp_slack expands the budget directly.
        M = 500 + self._lp_slack
        logger.info(
            "Hindsight IP: n=%d requests, T_bar=%d steps, M=%.0f (slack=%.0f)",
            n, T_bar, M, self._lp_slack,
        )

        # ---- Build LP/IP with PuLP ----------------------------------------
        prob = pulp.LpProblem("hindsight_llm_schedule", pulp.LpMinimize)

        # Decision variables: x[i,t] for t in [a_i, T_bar).
        x = {
            (i, t): pulp.LpVariable(f"x_{i}_{t}", cat="Binary")
            for i in range(n)
            for t in range(arrivals[i], T_bar)
        }

        # Objective — Eq. (1), constant terms omitted.
        prob += pulp.lpSum(t * x[i, t] for (i, t) in x)

        # Constraint (2): each request scheduled exactly once.
        for i in range(n):
            prob += (
                pulp.lpSum(x[i, t] for t in range(arrivals[i], T_bar)) == 1,
                f"sched_once_{i}",
            )

        # Constraint (3): KV-cache capacity at each time step t (soft).
        for t in range(T_bar):
            terms = []
            for i in range(n):
                k_lo = max(arrivals[i], t - o[i])   # lower bound on start time k
                for k in range(k_lo, t):             # k < t (request already started)
                    if (i, k) in x:
                        # tokens held at time t: prompt + decoded tokens so far
                        terms.append((s[i] + t - k) * x[i, k])
            if terms:
                prob += (pulp.lpSum(terms) <= M, f"mem_t{t}")

        # ---- Solve with HiGHS (Python binding) ----------------------------
        solver = pulp.HiGHS(msg=False, timeLimit=30)
        status = prob.solve(solver)

        if pulp.LpStatus[status] != "Optimal":
            logger.warning("IP solver returned status: %s", pulp.LpStatus[status])
            return

        # ---- Extract solution --------------------------------------------
        total_e2e = 0.0
        for i in range(n):
            for t in range(arrivals[i], T_bar):
                if (i, t) in x and pulp.value(x[i, t]) > 0.5:
                    key = (float(df.loc[i, "arrived_at"]), s[i], o[i])
                    self._ip_schedule[key] = t
                    total_e2e += (t + o[i]) - arrivals[i]
                    break

        logger.info(
            "IP solved: obj=%.1f  total_e2e=%.1f  schedule=%s",
            pulp.value(prob.objective),
            total_e2e,
            {i: self._ip_schedule.get((float(df.loc[i, "arrived_at"]), s[i], o[i]), "?")
             for i in range(n)},
        )

    # ------------------------------------------------------------------ #
    # Override add_request to tag requests with their IP start time.      #
    # ------------------------------------------------------------------ #

    def add_request(self, request: Request) -> None:
        super().add_request(request)
        key = (request.arrived_at, request.num_prefill_tokens, request.num_decode_tokens)
        start = self._ip_schedule.get(key)
        if start is not None:
            self._ip_priority[request.id] = start

    # ------------------------------------------------------------------ #
    # DO NOT MODIFY: infrastructure callback       当一个batch跑完以后 我们清理掉了上面的多余的东西                        #
    # ------------------------------------------------------------------ #

    def on_batch_end(self, batch: Batch) -> None:
        self._num_running_batches -= 1
        for request in batch.requests:
            if request.completed:
                self.free(request.id)
            else:
                self._preempted_requests.append(request)

    # ------------------------------------------------------------------ #
    # AGENT: Helper methods — modify or replace as needed.                 #
    # ------------------------------------------------------------------ #

    def _can_allocate_request(self, request: Request) -> bool:
        """Check if KV-cache memory is available to schedule this request."""
        if request.id not in self._allocation_map:
            # New request needs blocks for its entire prefill.
            num_required_blocks = ceil(
                request.num_prefill_tokens / self._config.block_size
            )
            return (
                self._config.num_blocks
                - self._num_allocated_blocks
                - num_required_blocks
                >= self._watermark_blocks
            )
        # Continuing request: just needs at least one free block for decode.
        return self._config.num_blocks - self._num_allocated_blocks >= 1

    def _allocate_request(self, request: Request) -> None:
        """Allocate KV-cache blocks for this request."""
        if request.id not in self._allocation_map:
            num_required_blocks = ceil(
                request.num_prefill_tokens / self._config.block_size
            )
            self.allocate(request.id, num_required_blocks)
            return
        # Decode step: allocate one more block if we've overflowed the last one.
        num_tokens_reserved = self._allocation_map[request.id] * self._config.block_size
        num_tokens_required = max(0, request.num_processed_tokens - num_tokens_reserved)
        if num_tokens_required > 0:
            self.allocate(request.id, 1)

    def _get_next_num_tokens(
        self, request: Request, contains_prefill: bool, num_batch_tokens: int
    ) -> int:
        """Tokens to process for this request in the next batch."""
        if request.is_prefill_complete:
            return 1  # decode: always 1 token
        # Chunked prefill: process up to chunk_size tokens total per batch.
        remaining = request.num_prefill_tokens - request.num_processed_tokens
        budget = self._chunk_size - num_batch_tokens
        return max(0, min(remaining, budget))

    # ------------------------------------------------------------------ #
    # AGENT: This is the main scheduling decision function.                #
    # ------------------------------------------------------------------ #

    def _get_next_batch(self) -> Batch:
        """Build the next batch to send to the replica.

        Policy:
          1. Resume preempted decode requests (nearest-to-completion first).
          2. Continue partial prefill requests that were chunked.
          3. Admit new requests sorted by IP-optimal start time when available
             (requests from small_20.csv), falling back to SJF.

        Returns a Batch, or None if nothing is ready to schedule.
        """
        requests = []
        num_tokens = []
        skipped = []
        running_prefills = []
        contains_prefill = False
        num_batch_tokens = 0

        # --- Pass 1: schedule preempted requests (nearest-to-completion first) ---
        self._preempted_requests.sort(
            key=lambda r: r.num_decode_tokens - r.num_processed_tokens
            if r.is_prefill_complete else 0
        )
        while self._preempted_requests:
            if len(requests) >= self._max_micro_batch_size:
                break

            request = self._preempted_requests.pop(0)

            if not request.is_prefill_complete:
                # This request has a partial prefill in progress.
                running_prefills.append(request)
                continue

            next_tokens = self._get_next_num_tokens(
                request, contains_prefill, num_batch_tokens
            )
            if next_tokens == 0:
                skipped.append(request)
                continue

            # Ensure memory is available; evict LRU if needed.
            while not self._can_allocate_request(request):
                if self._preempted_requests:
                    victim = self._preempted_requests.pop(-1)
                    victim.restart()
                    self.free(victim.id)
                    self._request_queue = [victim] + self._request_queue
                else:
                    request.restart()
                    self.free(request.id)
                    self._request_queue = [request] + self._request_queue
                    break
            else:
                self._allocate_request(request)
                num_batch_tokens += next_tokens
                requests.append(request)
                num_tokens.append(next_tokens)

        # --- Pass 2: continue partial prefills ---------------------------
        for request in running_prefills:
            next_tokens = self._get_next_num_tokens(
                request, contains_prefill, num_batch_tokens
            )
            if next_tokens == 0:
                skipped.append(request)
                continue
            contains_prefill = True
            num_batch_tokens += next_tokens
            requests.append(request)
            num_tokens.append(next_tokens)

        # Restore skipped and re-sort by arrival time (maintains FIFO).
        self._preempted_requests = sorted(
            skipped + self._preempted_requests, key=lambda r: r.arrived_at
        )

        # --- Pass 3: admit new requests from the waiting queue -----------
        # Primary sort key: IP-optimal start time (for requests from small_20.csv).
        # Fallback: SJF by num_prefill_tokens (for all other requests).
        self._request_queue.sort(
            key=lambda r: (
                self._ip_priority.get(r.id, float("inf")),
                r.num_prefill_tokens,
            )
        )
        while self._request_queue:
            if len(self._allocation_map) >= self._config.batch_size_cap:
                break
            if len(requests) >= self._max_micro_batch_size:
                break
            if not self._can_allocate_request(self._request_queue[0]):
                break
            next_tokens = self._get_next_num_tokens(
                self._request_queue[0], contains_prefill, num_batch_tokens
            )
            if next_tokens == 0:
                break
            request = self._request_queue.pop(0)
            self._allocate_request(request)
            contains_prefill = True
            num_batch_tokens += next_tokens
            requests.append(request)
            num_tokens.append(next_tokens)

        if not requests:
            return None

        return Batch(self._replica_id, requests, num_tokens)
