#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import run_trajectory
from src.config import LLMConfig
from src.datasets import load_benchmark
from src.diagnostics import analyze_trajectories, format_report, load_trajectories, plot_pilot_figure
from src.llm_client import CachedLLMClient, MockLLMClient
from src.retriever import LocalBM25Retriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment A Pilot trajectory collection & diagnostics.")
    parser.add_argument("--dataset", type=str, default="hotpotqa", choices=["hotpotqa", "musique", "synthetic"])
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--corpus-limit", type=int, default=None, help="Optional cap on corpus size for quick tests.")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent API workers.")
    parser.add_argument("--model", type=str, default=None, help="Override LLM_MODEL from .env.")
    parser.add_argument("--base-url", type=str, default=None, help="Override LLM_BASE_URL from .env.")
    parser.add_argument("--mock", action="store_true", help="Use zero-cost MockLLMClient for offline smoke test.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-continue-wrong", action="store_true", help="Disable forced continuation after wrong native stop.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mock:
        llm_client = MockLLMClient()
        model_tag = "mock"
    else:
        cfg = LLMConfig.from_env(model=args.model, base_url=args.base_url)
        llm_client = CachedLLMClient(cfg)
        model_tag = cfg.model.replace("/", "_")

    out_dir = args.output_dir or (PROJECT_ROOT / "outputs" / f"pilot_{args.dataset}_{model_tag}_n{args.num_samples}")
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / "trajectories.jsonl"

    print(f"[1/4] Loading dataset={args.dataset} (split={args.split}, n={args.num_samples})...")
    examples, corpus = load_benchmark(
        name=args.dataset,
        split=args.split,
        num_samples=args.num_samples,
        seed=args.seed,
        corpus_limit=args.corpus_limit,
    )
    print(f"      Loaded {len(examples)} questions and {len(corpus)} corpus passages.")

    print("[2/4] Building local BM25 index (bm25s)...")
    retriever = LocalBM25Retriever(corpus)

    # Support resuming from partially completed trajectories.jsonl
    done_qids: set[str] = set()
    if traj_path.exists():
        existing = load_trajectories(traj_path)
        done_qids = {str(r["qid"]) for r in existing}
        if done_qids:
            print(f"      Resuming: found {len(done_qids)} already completed trajectories.")

    pending = [ex for ex in examples if ex.qid not in done_qids]

    if pending:
        print(f"[3/4] Collecting trajectories for {len(pending)} questions (workers={args.workers})...")
        with traj_path.open("a", encoding="utf-8") as fout:
            if args.workers <= 1:
                for ex in tqdm(pending, desc="Trajectories"):
                    rec = run_trajectory(
                        example=ex,
                        llm_client=llm_client,
                        retriever=retriever,
                        max_steps=args.max_steps,
                        top_k=args.top_k,
                        probe_every_step=True,
                        continue_after_wrong_stop=not args.no_continue_wrong,
                    )
                    fout.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
                    fout.flush()
            else:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futures = {
                        pool.submit(
                            run_trajectory,
                            ex,
                            llm_client,
                            retriever,
                            args.max_steps,
                            args.top_k,
                            True,
                            not args.no_continue_wrong,
                        ): ex.qid
                        for ex in pending
                    }
                    for fut in tqdm(as_completed(futures), total=len(futures), desc="Trajectories"):
                        rec = fut.result()
                        fout.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
                        fout.flush()
    else:
        print("[3/4] All trajectories already cached on disk.")

    print("[4/4] Running Oracle diagnostics & plotting Figure 1...")
    all_trajs = load_trajectories(traj_path)
    summary = analyze_trajectories(all_trajs)
    print(format_report(summary))

    diag_json = out_dir / "diagnostics.json"
    diag_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    fig_path = out_dir / "fig1_pilot_diagnostics.png"
    plot_pilot_figure(summary, fig_path)
    print(f"\nSaved trajectories : {traj_path}")
    print(f"Saved diagnostics  : {diag_json}")
    print(f"Saved Figure 1     : {fig_path}")


if __name__ == "__main__":
    main()
