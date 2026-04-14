#!/usr/bin/env python3
"""
Fixed simulation harness for Vidur autoresearch.

Usage:
    python run_experiment.py [--run_id RUN_ID]

Output:
    results/<YYYY-MM-DD_HH-MM>/results.csv  — all runs in this session
    /tmp cleaned up automatically after each run.
"""

import argparse
import csv
import os
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).parent.resolve()
VIDUR_ROOT = PROJECT_ROOT / "repos" / "vidur"
SCHEDULERS_DIR = PROJECT_ROOT / "schedulers"
RESULTS_DIR = PROJECT_ROOT / "results"

sys.path.insert(0, str(VIDUR_ROOT))
sys.path.insert(0, str(SCHEDULERS_DIR))
os.chdir(str(VIDUR_ROOT))

import pandas as pd

from vidur.config import (
    ClusterConfig, MetricsConfig, ReplicaConfig,
    RoundRobinGlobalSchedulerConfig, SarathiSchedulerConfig,
    SimulationConfig, TraceRequestGeneratorConfig,
)
from vidur.scheduler.replica_scheduler.replica_scheduler_registry import ReplicaSchedulerRegistry
from vidur.simulator import Simulator
from vidur.types import ReplicaSchedulerType
from vidur.utils.random import set_seeds

try:
    from vidur.config import LinearRegressionExecutionTimePredictorConfig
    PREDICTOR_CONFIG_CLASS = LinearRegressionExecutionTimePredictorConfig
except ImportError:
    from vidur.config import RandomForrestExecutionTimePredictorConfig
    PREDICTOR_CONFIG_CLASS = RandomForrestExecutionTimePredictorConfig

from my_replica_scheduler import MyReplicaScheduler
ReplicaSchedulerRegistry.unregister(ReplicaSchedulerType.SARATHI)
ReplicaSchedulerRegistry.register(ReplicaSchedulerType.SARATHI, MyReplicaScheduler)

# =============================================================================
# FIXED CONSTANTS
# =============================================================================
SEED = 42
MODEL_NAME = "meta-llama/Llama-2-7b-hf"
DEVICE = "a100"
NETWORK_DEVICE = "a100_pairwise_nvlink"
NUM_PIPELINE_STAGES = 1
TENSOR_PARALLEL_SIZE = 1
TRACE_FILE = str(PROJECT_ROOT / "traces" / "small_20.csv")
MAX_TOKENS = 4096
CHUNK_SIZE = 512
BATCH_SIZE_CAP = 128
BLOCK_SIZE = 16

# Session folder — auto-generated once per batch of experiments
_SESSION = os.environ.get("VIDUR_SESSION") or datetime.now().strftime("%Y-%m-%d_%H-%M")
SESSION_DIR = RESULTS_DIR / _SESSION
LP_SLACK = float(os.environ.get("LP_SLACK", "0"))


# =============================================================================
# SCORE FORMULA
# =============================================================================
def compute_score(mean_e2e, p95_e2e, mean_ttft):
    return 0.5 * mean_e2e + 0.3 * p95_e2e + 0.2 * mean_ttft


# =============================================================================
# SIMULATION
# =============================================================================
@dataclass
class _RunConfig(SimulationConfig):
    pass


def run_simulation(tmp_prefix):
    config = _RunConfig(
        seed=SEED,
        log_level="warning",
        cluster_config=ClusterConfig(
            num_replicas=1,
            replica_config=ReplicaConfig(
                model_name=MODEL_NAME, device=DEVICE,
                network_device=NETWORK_DEVICE,
                num_pipeline_stages=NUM_PIPELINE_STAGES,
                tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            ),
            global_scheduler_config=RoundRobinGlobalSchedulerConfig(),
            replica_scheduler_config=SarathiSchedulerConfig(
                batch_size_cap=BATCH_SIZE_CAP,
                chunk_size=CHUNK_SIZE,
                block_size=BLOCK_SIZE,
            ),
        ),
        request_generator_config=TraceRequestGeneratorConfig(
            trace_file=TRACE_FILE, max_tokens=MAX_TOKENS, seed=SEED,
        ),
        execution_time_predictor_config=PREDICTOR_CONFIG_CLASS(),
        metrics_config=MetricsConfig(
            output_dir=tmp_prefix, write_metrics=True,
            write_json_trace=False, enable_chrome_trace=False,
            store_request_metrics=True, store_batch_metrics=False,
            store_utilization_metrics=False, store_operation_metrics=False,
            store_token_completion_metrics=False, store_plots=False,
            save_table_to_wandb=False, wandb_project=None,
        ),
    )
    set_seeds(SEED)
    sim = Simulator(config)
    sim.run()
    sim._write_output()
    return config.metrics_config.output_dir


# =============================================================================
# METRICS
# =============================================================================
def extract_metrics(output_dir):
    csv_path = os.path.join(output_dir, "request_metrics.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"request_metrics.csv not found at {csv_path}.")
    df = pd.read_csv(csv_path)
    e2e = df["request_e2e_time"].dropna()
    ttft = df["prefill_e2e_time"].dropna()
    sched = df["request_scheduling_delay"].dropna()
    if len(e2e) == 0:
        raise ValueError("No completed requests.")
    return {
        "num_requests": int(len(e2e)),
        "score": round(compute_score(float(e2e.mean()), float(e2e.quantile(0.95)), float(ttft.mean()) if len(ttft) > 0 else float("nan")), 6),
        "mean_e2e_s": round(float(e2e.mean()), 6),
        "p95_e2e_s": round(float(e2e.quantile(0.95)), 6),
        "p99_e2e_s": round(float(e2e.quantile(0.99)), 6),
        "mean_ttft_s": round(float(ttft.mean()) if len(ttft) > 0 else float("nan"), 6),
        "p95_ttft_s": round(float(ttft.quantile(0.95)) if len(ttft) > 0 else float("nan"), 6),
        "mean_sched_delay_s": round(float(sched.mean()) if len(sched) > 0 else float("nan"), 6),
    }


# =============================================================================
# SAVE TO CSV
# =============================================================================
def save_to_csv(run_id, metrics):
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = SESSION_DIR / "results.csv"
    fields = ["run_id", "score", "mean_e2e_s", "p95_e2e_s", "p99_e2e_s",
              "mean_ttft_s", "p95_ttft_s", "mean_sched_delay_s", "num_requests", "elapsed_s"]
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerow({k: metrics.get(k, "") for k in fields} | {"run_id": run_id})


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", default=None)
    args = parser.parse_args()
    run_id = args.run_id or f"run_{int(time.time())}"
    tmp_prefix = f"/tmp/vidur_sim_{run_id}"

    print(f"[run_experiment] session={_SESSION}  run_id={run_id}")
    t0 = time.time()
    actual_output_dir = run_simulation(tmp_prefix)
    elapsed = time.time() - t0

    metrics = extract_metrics(actual_output_dir)
    metrics["elapsed_s"] = round(elapsed, 1)
    save_to_csv(run_id, metrics)

    # Clean up /tmp
    shutil.rmtree(tmp_prefix, ignore_errors=True)

    print("---")
    print(f"session:           {_SESSION}")
    print(f"run_id:            {run_id}")
    print(f"score:             {metrics['score']:.6f}  ← lower is better")
    print(f"mean_e2e_s:        {metrics['mean_e2e_s']:.6f}")
    print(f"p95_e2e_s:         {metrics['p95_e2e_s']:.6f}")
    print(f"mean_ttft_s:       {metrics['mean_ttft_s']:.6f}")
    print(f"num_requests:      {metrics['num_requests']}")
    print(f"elapsed_s:         {metrics['elapsed_s']}")
    print(f"results saved to:  {SESSION_DIR}/results.csv")

    return metrics


if __name__ == "__main__":
    main()
