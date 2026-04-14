#!/usr/bin/env python3
"""
Compare results across experiment runs.

Usage:
    python summarize_results.py                  # show all results, sorted by score
    python summarize_results.py --top 5          # show top 5 only
    python summarize_results.py --baseline baseline  # compare to baseline run
"""

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
RESULTS_DIR = PROJECT_ROOT / "results"


def load_results() -> list:
    results = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        try:
            with open(path) as f:
                data = json.load(f)
            data.setdefault("run_id", path.stem)
            results.append(data)
        except Exception as e:
            print(f"Warning: could not load {path}: {e}")
    return results


def format_row(r: dict, baseline: dict = None) -> str:
    score = r.get("score", float("nan"))
    mean_e2e = r.get("mean_e2e_s", float("nan"))
    p95_e2e = r.get("p95_e2e_s", float("nan"))
    mean_ttft = r.get("mean_ttft_s", float("nan"))

    delta = ""
    if baseline is not None and "score" in baseline:
        d = score - baseline["score"]
        sign = "+" if d >= 0 else ""
        delta = f"  ({sign}{d:.4f} vs baseline)"

    return (
        f"  {r.get('run_id', '?'):<20}  "
        f"score={score:.6f}{delta}  "
        f"e2e={mean_e2e:.4f}s  "
        f"p95={p95_e2e:.4f}s  "
        f"ttft={mean_ttft:.4f}s"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=0, help="Show only top N results.")
    parser.add_argument(
        "--baseline", default="baseline", help="Run ID to use as baseline for delta."
    )
    args = parser.parse_args()

    results = load_results()
    if not results:
        print("No results found in results/")
        return

    results.sort(key=lambda r: r.get("score", float("inf")))

    baseline = next((r for r in results if r.get("run_id") == args.baseline), None)

    display = results[: args.top] if args.top > 0 else results

    print(f"\n{'=' * 70}")
    print(f"  Vidur Autoresearch Results  ({len(display)} runs shown)")
    print(f"  Sorted by score — lower is better")
    if baseline:
        print(f"  Baseline: {baseline['run_id']}  score={baseline['score']:.6f}")
    print(f"{'=' * 70}")

    for i, r in enumerate(display):
        marker = "* " if r.get("run_id") == args.baseline else "  "
        print(f"{marker}{i+1:>3}. {format_row(r, baseline)}")

    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
