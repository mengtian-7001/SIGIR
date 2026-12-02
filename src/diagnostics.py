from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score


def load_trajectories(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def analyze_trajectories(trajectories: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute core Experiment A Pilot diagnostics:
    - Native EM / F1 / avg retrieval steps
    - Redundant Search Rate (already correct before native_stop_step)
    - Context Pollution Rate (correct at some earlier t1 < t2, wrong at later t2 or at native stop)
    - Premature Stop Rate (native stop wrong, but later forced step becomes right)
    - Oracle Early-Stop + Rollback Upper Bound (EM & retrieval savings)
    - Per-signal AUROC for predicting (a) redundant/no-further-gain step and (b) pollution step
    """
    n = len(trajectories)
    if n == 0:
        return {}

    native_ems: list[float] = []
    native_f1s: list[float] = []
    native_steps: list[int] = []

    oracle_ems: list[float] = []
    oracle_f1s: list[float] = []
    oracle_steps: list[int] = []

    redundant_count = 0
    redundant_saved_steps: list[int] = []
    pollution_vs_native_count = 0
    pollution_any_step_count = 0
    premature_stop_count = 0
    zero_retrieval_correct = 0
    always_wrong_count = 0

    # Per-step accuracy curve
    max_step = max((s["step"] for tr in trajectories for s in tr["steps"]), default=0)
    step_ems: dict[int, list[float]] = {t: [] for t in range(max_step + 1)}
    step_recalls: dict[int, list[float]] = {t: [] for t in range(max_step + 1)}

    # Signal datasets for AUROC
    signal_rows_stop: list[dict[str, float]] = []
    labels_can_stop: list[int] = []  # 1 if no future step strictly improves EM over current step
    signal_rows_pollute: list[dict[str, float]] = []
    labels_polluted: list[int] = []  # 1 if current step EM < max previous step EM

    for tr in trajectories:
        steps = sorted(tr["steps"], key=lambda x: x["step"])
        step_map = {s["step"]: s for s in steps}

        n_em = float(tr["native_em"])
        n_f1 = float(tr["native_f1"])
        n_stop = int(tr["native_stop_step"])
        native_ems.append(n_em)
        native_f1s.append(n_f1)
        native_steps.append(n_stop)

        if 0 in step_map and step_map[0]["forced_em"] >= 1.0:
            zero_retrieval_correct += 1

        # Populate per-step accuracy (carry forward last known state if trajectory stopped early)
        last_em = 0.0
        last_rec = 0.0
        for t in range(max_step + 1):
            if t in step_map:
                last_em = float(step_map[t]["forced_em"])
                last_rec = float(step_map[t]["gold_title_recall"])
            step_ems[t].append(last_em)
            step_recalls[t].append(last_rec)

        # Native prefix steps (0 .. native_stop_step)
        prefix_steps = [s for s in steps if s["step"] <= n_stop]
        after_steps = [s for s in steps if s["step"] > n_stop]

        # Best step over full trajectory (Oracle)
        best_em = max((float(s["forced_em"]) for s in steps), default=n_em)
        best_f1 = max((float(s["forced_f1"]) for s in steps), default=n_f1)
        earliest_best = min(
            (s["step"] for s in steps if float(s["forced_em"]) >= best_em),
            default=n_stop,
        )
        oracle_ems.append(best_em)
        oracle_f1s.append(best_f1)
        oracle_steps.append(earliest_best if best_em > 0 else min(1, n_stop))

        if best_em < 1.0:
            always_wrong_count += 1

        # 1. Redundant Search: correct at some t < native_stop_step AND still correct at native_stop
        earliest_prefix_correct = min(
            (s["step"] for s in prefix_steps if float(s["forced_em"]) >= 1.0),
            default=None,
        )
        if earliest_prefix_correct is not None and earliest_prefix_correct < n_stop and n_em >= 1.0:
            redundant_count += 1
            redundant_saved_steps.append(n_stop - earliest_prefix_correct)

        # 2. Context Pollution:
        #    (a) vs native: some earlier step t < n_stop was correct, yet native answer at n_stop is wrong!
        if earliest_prefix_correct is not None and earliest_prefix_correct < n_stop and n_em < 1.0:
            pollution_vs_native_count += 1

        #    (b) any step along full trajectory where EM drops from 1 -> 0
        had_correct = False
        had_drop = False
        for s in steps:
            em_t = float(s["forced_em"])
            if had_correct and em_t < 1.0:
                had_drop = True
            if em_t >= 1.0:
                had_correct = True
        if had_drop:
            pollution_any_step_count += 1

        # 3. Premature Stop: native stopped wrong, but a later step achieved EM=1
        if n_em < 1.0 and any(float(s["forced_em"]) >= 1.0 for s in after_steps):
            premature_stop_count += 1

        # 4. Collect per-step IR signals for predictability check
        ret_steps = [s for s in steps if s["step"] >= 1]
        for idx, s in enumerate(ret_steps):
            sig = s.get("signals") or {}
            if len(sig) <= 1:
                continue
            curr_em = float(s["forced_em"])
            future_max_em = max((float(x["forced_em"]) for x in ret_steps[idx + 1 :]), default=curr_em)
            can_stop = int(future_max_em <= curr_em)
            signal_rows_stop.append(sig)
            labels_can_stop.append(can_stop)

            prev_max_em = max(
                (float(x["forced_em"]) for x in steps if x["step"] < s["step"]),
                default=0.0,
            )
            polluted = int(prev_max_em > curr_em)
            signal_rows_pollute.append(sig)
            labels_polluted.append(polluted)

    # Compute per-feature AUROC
    signal_auroc_stop = _compute_feature_aurocs(signal_rows_stop, labels_can_stop)
    signal_auroc_pollute = _compute_feature_aurocs(signal_rows_pollute, labels_polluted)

    avg_native_steps = float(np.mean(native_steps))
    avg_oracle_steps = float(np.mean(oracle_steps))

    summary = {
        "num_examples": n,
        "native_em": float(np.mean(native_ems)),
        "native_f1": float(np.mean(native_f1s)),
        "native_avg_steps": avg_native_steps,
        "oracle_em": float(np.mean(oracle_ems)),
        "oracle_f1": float(np.mean(oracle_f1s)),
        "oracle_avg_steps": avg_oracle_steps,
        "oracle_em_gain": float(np.mean(oracle_ems) - np.mean(native_ems)),
        "oracle_step_reduction_pct": (
            (avg_native_steps - avg_oracle_steps) / max(avg_native_steps, 1e-6) * 100.0
        ),
        "zero_retrieval_correct_rate": zero_retrieval_correct / n,
        "redundant_search_rate": redundant_count / n,
        "avg_redundant_steps_when_redundant": (
            float(np.mean(redundant_saved_steps)) if redundant_saved_steps else 0.0
        ),
        "context_pollution_vs_native_rate": pollution_vs_native_count / n,
        "context_pollution_any_step_rate": pollution_any_step_count / n,
        "premature_stop_rate": premature_stop_count / n,
        "always_wrong_rate": always_wrong_count / n,
        "per_step_em": {str(t): float(np.mean(vals)) for t, vals in step_ems.items()},
        "per_step_gold_recall": {str(t): float(np.mean(vals)) for t, vals in step_recalls.items()},
        "top_signals_stop_auroc": signal_auroc_stop[:8],
        "top_signals_pollute_auroc": signal_auroc_pollute[:8],
    }
    return summary


def _compute_feature_aurocs(
    rows: list[dict[str, float]],
    labels: list[int],
) -> list[dict[str, Any]]:
    if not rows or len(set(labels)) < 2:
        return []
    keys = sorted(rows[0].keys())
    results = []
    y = np.array(labels)
    for k in keys:
        vals = np.array([float(r.get(k, 0.0)) for r in rows])
        if np.std(vals) < 1e-9:
            continue
        auc = float(roc_auc_score(y, vals))
        # Direction-agnostic predictive power + sign
        direction = "+" if auc >= 0.5 else "-"
        results.append(
            {
                "signal": k,
                "auroc": max(auc, 1.0 - auc),
                "raw_auroc": auc,
                "direction": direction,
            }
        )
    results.sort(key=lambda x: x["auroc"], reverse=True)
    return results


def plot_pilot_figure(summary: dict[str, Any], out_path: Path) -> None:
    """Generate publication-style Figure 1 diagnostics plot for Experiment A."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)

    # Panel A: Failure & Waste Breakdown
    ax = axes[0]
    categories = [
        "Zero-Ret\nSolvable",
        "Redundant\nSearch",
        "Context\nPollution\n(vs Native)",
        "Context\nPollution\n(Any Step)",
        "Premature\nStop",
    ]
    values = [
        summary["zero_retrieval_correct_rate"] * 100,
        summary["redundant_search_rate"] * 100,
        summary["context_pollution_vs_native_rate"] * 100,
        summary["context_pollution_any_step_rate"] * 100,
        summary["premature_stop_rate"] * 100,
    ]
    colors = ["#4C78A8", "#F58518", "#E45756", "#B22222", "#72B7B2"]
    bars = ax.bar(categories, values, color=colors, width=0.58, edgecolor="#222222", linewidth=0.6)
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.8,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylabel("Percentage of Questions (%)")
    ax.set_title("A. Agentic Search Failure & Waste Modes")
    ax.set_ylim(0, max(values + [15.0]) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Per-Step EM vs Gold Recall + Oracle Reference
    ax2 = axes[1]
    steps_x = sorted(int(k) for k in summary["per_step_em"].keys())
    ems_y = [summary["per_step_em"][str(t)] * 100 for t in steps_x]
    rec_y = [summary["per_step_gold_recall"][str(t)] * 100 for t in steps_x]

    ax2.plot(steps_x, ems_y, marker="o", linewidth=2.2, color="#1F77B4", label="Forced-Answer EM@t")
    ax2.plot(steps_x, rec_y, marker="s", linewidth=2.0, linestyle="--", color="#2CA02C", label="Gold Doc Recall@t")
    ax2.axhline(
        summary["native_em"] * 100,
        color="#FF7F0E",
        linestyle=":",
        linewidth=1.8,
        label=f"Native Agent EM ({summary['native_em']*100:.1f}%, {summary['native_avg_steps']:.2f} steps)",
    )
    ax2.axhline(
        summary["oracle_em"] * 100,
        color="#D62728",
        linestyle="-.",
        linewidth=1.8,
        label=f"Oracle Stop+Rollback ({summary['oracle_em']*100:.1f}%, {summary['oracle_avg_steps']:.2f} steps)",
    )
    ax2.set_xlabel("Retrieval Step t")
    ax2.set_ylabel("Score (%)")
    ax2.set_xticks(steps_x)
    ax2.set_title("B. Trajectory Accuracy vs. Retrieval Depth")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def format_report(summary: dict[str, Any]) -> str:
    lines = [
        "=" * 64,
        f"EXPERIMENT A PILOT DIAGNOSTICS (N = {summary['num_examples']})",
        "=" * 64,
        f"Native Agent          : EM = {summary['native_em']*100:5.2f}% | F1 = {summary['native_f1']*100:5.2f}% | Avg Steps = {summary['native_avg_steps']:.2f}",
        f"Oracle Stop+Rollback  : EM = {summary['oracle_em']*100:5.2f}% | F1 = {summary['oracle_f1']*100:5.2f}% | Avg Steps = {summary['oracle_avg_steps']:.2f}",
        f"Oracle Potential Gain : +{summary['oracle_em_gain']*100:5.2f}% EM | -{summary['oracle_step_reduction_pct']:.1f}% retrieval calls",
        "-" * 64,
        f"Zero-Retrieval Solvable Rate      : {summary['zero_retrieval_correct_rate']*100:5.2f}%",
        f"Redundant Search Rate             : {summary['redundant_search_rate']*100:5.2f}% (avg {summary['avg_redundant_steps_when_redundant']:.2f} wasted steps)",
        f"Context Pollution Rate (vs Native): {summary['context_pollution_vs_native_rate']*100:5.2f}%",
        f"Context Pollution Rate (Any Step) : {summary['context_pollution_any_step_rate']*100:5.2f}%",
        f"Premature Stop Rate               : {summary['premature_stop_rate']*100:5.2f}%",
        f"Always Wrong Rate                 : {summary['always_wrong_rate']*100:5.2f}%",
        "-" * 64,
        "Top IR Signals Predicting 'Can Stop Now' (AUROC):",
    ]
    for item in summary.get("top_signals_stop_auroc", [])[:5]:
        lines.append(f"  {item['signal']:<26s} AUROC = {item['auroc']:.3f} ({item['direction']})")
    lines.append("Top IR Signals Predicting 'Context Pollution' (AUROC):")
    for item in summary.get("top_signals_pollute_auroc", [])[:5]:
        lines.append(f"  {item['signal']:<26s} AUROC = {item['auroc']:.3f} ({item['direction']})")
    lines.append("=" * 64)
    return "\n".join(lines)
