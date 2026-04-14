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

from math import ceil

from vidur.entities.batch import Batch, Request
from vidur.scheduler.replica_scheduler.base_replica_scheduler import (
    BaseReplicaScheduler,
)


class MyReplicaScheduler(BaseReplicaScheduler):
    # ------------------------------------------------------------------ #
    # AGENT: You can add class-level hyperparameter overrides here.        #
    # Example:                                                              #
    #   CHUNK_SIZE_OVERRIDE = 256   # override config.chunk_size           #
    #   MAX_BATCH_OVERRIDE = 64     # override config.batch_size_cap       #
    # ------------------------------------------------------------------ #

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

        # AGENT: Add any additional state here.

    # ------------------------------------------------------------------ #
    # DO NOT MODIFY: infrastructure callback                               #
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

        Current policy (Sarathi-style chunked prefill):
          1. Resume preempted decode requests (FIFO by arrival time).
          2. Continue partial prefill requests that were chunked.
          3. Admit new requests from the queue (FIFO), chunked to budget.

        Returns a Batch, or None if nothing is ready to schedule.
        """
        requests = []
        num_tokens = []
        skipped = []
        running_prefills = []
        contains_prefill = False
        num_batch_tokens = 0

        # --- Pass 1: schedule preempted requests (decode-first) ----------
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
        # SJF: sort by prefill length so shorter jobs are admitted first.
        self._request_queue.sort(key=lambda r: r.num_prefill_tokens)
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
