#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.controller import evaluate_all_policies, plot_pareto_curve
from src.diagnostics import load_trajectories


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RUOS-Rollback stopping policy on cached trajectories.")
    parser.add_argument("--trajectories", type=Path, required=True, help="Path to trajectories.jsonl from run_pilot.py")
    parser.add_argument("--backend", type=str, default="linear", choices=["linear", "gbdt"])
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trajs = load_trajectories(args.trajectories)
    out_dir = args.output_dir or args.trajectories.parent

    print(f"Evaluating RUOS-Rollback ({args.backend}, {args.n_splits}-fold CV) on {len(trajs)} trajectories...")
    results = evaluate_all_policies(trajs, n_splits=args.n_splits, backend=args.backend)

    print("\n" + "=" * 78)
    print(f"{'Policy':<32s} | {'EM (%)':>7s} | {'F1 (%)':>7s} | {'Avg Steps':>9s} | {'Rollback%':>9s}")
    print("-" * 78)
    for group in ["native", "fixed", "unsupervised_stop", "ruos_binary", "ruos_rollback"]:
        for r in results[group]:
            print(
                f"{r.name:<32s} | {r.em*100:7.2f} | {r.f1*100:7.2f} | {r.avg_steps:9.2f} | {r.rollback_rate*100:8.1f}%"
            )
        if results[group]:
            print("-" * 78)

    json_path = out_dir / f"pareto_results_{args.backend}.json"
    serializable = {k: [asdict(item) for item in v] for k, v in results.items()}
    json_path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")

    fig_path = out_dir / f"fig2_pareto_{args.backend}.png"
    plot_pareto_curve(results, fig_path)
    print(f"Saved results : {json_path}")
    print(f"Saved Figure 2: {fig_path}")


if __name__ == "__main__":
    main()
