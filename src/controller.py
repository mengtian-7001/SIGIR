from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_KEYS = [
    "step_idx",
    "top1_score",
    "topk_mean_score",
    "topk_std_score",
    "score_drop_1_k",
    "score_gap_1_2",
    "score_entropy",
    "delta_top1_score",
    "delta_mean_score",
    "rel_to_best_top1",
    "doc_novelty_ratio",
    "jaccard_prev_docs",
    "cum_unique_docs",
    "query_drift_orig",
    "query_sim_prev",
    "query_dup_max_sim",
    "bridge_entity_overlap",
    "q_coverage",
    "delta_q_coverage",
    "q_ent_coverage",
    "noise_expansion_ratio",
    "context_char_len",
    "unsupervised_utility",
]


@dataclass
class PolicyResult:
    name: str
    cost_lambda: float
    em: float
    f1: float
    avg_steps: float
    rollback_rate: float


def _vec(signals: dict[str, float]) -> np.ndarray:
    return np.array([float(signals.get(k, 0.0)) for k in FEATURE_KEYS], dtype=np.float64)


class RUOSRollbackController:
    """Retrieval-Utility Optimal Stopping & Evidence Rollback (RUOS-Rollback).

    At step t >= 1, predicts:
      1. delta_v(s_t) = E[max_{tau > t} R_tau - R_t | s_t]  (expected marginal value of continuing)
      2. q_hat(s_t)   = P(R_t = 1 | s_t)                    (state evidence quality score)

    Policy with retrieval cost parameter lambda >= 0:
      - If delta_v(s_t) > lambda: CONTINUE
      - Else STOP and select t* = argmax_{1 <= tau <= t} q_hat(s_tau)
          * If t* == t: STOP (answer with current evidence)
          * If t* <  t: ROLLBACK & STOP (answer with clean historical state s_{t*})
    """

    def __init__(self, backend: str = "linear") -> None:
        self.backend = backend
        if backend == "gbdt":
            self.cont_model: Any = HistGradientBoostingRegressor(max_depth=3, max_iter=80, random_state=42)
            self.qual_model: Any = HistGradientBoostingClassifier(max_depth=3, max_iter=80, random_state=42)
        else:
            self.cont_model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            self.qual_model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500))
        self._const_qual: float | None = None

    def fit(self, train_trajectories: list[dict[str, Any]]) -> None:
        X: list[np.ndarray] = []
        y_cont: list[float] = []
        y_qual: list[int] = []

        for tr in train_trajectories:
            ret_steps = sorted([s for s in tr["steps"] if s["step"] >= 1], key=lambda x: x["step"])
            for idx, s in enumerate(ret_steps):
                curr_r = float(s["forced_f1"])  # denser than binary EM for smooth value estimation
                future_best = max((float(x["forced_f1"]) for x in ret_steps[idx + 1 :]), default=curr_r)
                marginal_gain = max(0.0, future_best - curr_r)
                X.append(_vec(s.get("signals") or {}))
                y_cont.append(marginal_gain)
                y_qual.append(int(float(s["forced_em"]) >= 1.0))

        X_arr = np.vstack(X)
        y_cont_arr = np.array(y_cont, dtype=np.float64)
        y_qual_arr = np.array(y_qual, dtype=np.int32)

        self.cont_model.fit(X_arr, y_cont_arr)
        if len(set(y_qual_arr)) < 2:
            self._const_qual = float(np.mean(y_qual_arr))
        else:
            self._const_qual = None
            self.qual_model.fit(X_arr, y_qual_arr)

    def predict_step(self, signals: dict[str, float]) -> tuple[float, float]:
        x = _vec(signals).reshape(1, -1)
        delta_v = float(self.cont_model.predict(x)[0])
        if self._const_qual is not None:
            q_hat = self._const_qual
        else:
            q_hat = float(self.qual_model.predict_proba(x)[0, 1])
        return delta_v, q_hat

    def replay_trajectory(
        self,
        tr: dict[str, Any],
        cost_lambda: float,
        enable_rollback: bool = True,
        rollback_margin: float = 0.03,
    ) -> tuple[float, float, int, bool]:
        """Replay policy on a cached trajectory. Returns (em, f1, steps_used, did_rollback)."""
        ret_steps = sorted([s for s in tr["steps"] if s["step"] >= 1], key=lambda x: x["step"])
        if not ret_steps:
            return float(tr["native_em"]), float(tr["native_f1"]), 0, False

        qual_history: list[tuple[int, float, dict[str, Any]]] = []
        chosen_step = ret_steps[-1]
        steps_used = ret_steps[-1]["step"]

        for idx, s in enumerate(ret_steps):
            delta_v, q_hat = self.predict_step(s.get("signals") or {})
            qual_history.append((s["step"], q_hat, s))
            is_last = idx == len(ret_steps) - 1
            if delta_v <= cost_lambda or is_last:
                chosen_step = s
                steps_used = s["step"]
                break

        did_rollback = False
        if enable_rollback and len(qual_history) > 1:
            curr_step_num, curr_q, curr_rec = qual_history[-1]
            best_step_num, best_q, best_rec = max(qual_history, key=lambda item: item[1])
            if best_step_num < curr_step_num and (best_q - curr_q) >= rollback_margin:
                chosen_step = best_rec
                did_rollback = True

        return float(chosen_step["forced_em"]), float(chosen_step["forced_f1"]), int(steps_used), did_rollback


def evaluate_all_policies(
    trajectories: list[dict[str, Any]],
    lambdas: list[float] | None = None,
    n_splits: int = 5,
    backend: str = "linear",
) -> dict[str, list[PolicyResult]]:
    """Evaluate Native Agent, Fixed-Step, Binary Optimal Stopping, and RUOS-Rollback via K-fold CV."""
    if lambdas is None:
        lambdas = [0.00, 0.02, 0.04, 0.06, 0.08, 0.12, 0.18, 0.25]

    results: dict[str, list[PolicyResult]] = {
        "native": [],
        "fixed": [],
        "unsupervised_stop": [],
        "ruos_binary": [],
        "ruos_rollback": [],
    }

    # 1. Native Agent baseline
    results["native"].append(
        PolicyResult(
            name="Native Agent",
            cost_lambda=0.0,
            em=float(np.mean([tr["native_em"] for tr in trajectories])),
            f1=float(np.mean([tr["native_f1"] for tr in trajectories])),
            avg_steps=float(np.mean([tr["native_stop_step"] for tr in trajectories])),
            rollback_rate=0.0,
        )
    )

    # 2. Fixed-step baselines (t = 1..max_step)
    max_step = max((s["step"] for tr in trajectories for s in tr["steps"]), default=1)
    for k in range(1, max_step + 1):
        ems, f1s, stps = [], [], []
        for tr in trajectories:
            ret = sorted([s for s in tr["steps"] if s["step"] >= 1], key=lambda x: x["step"])
            if not ret:
                continue
            cand = [s for s in ret if s["step"] <= k]
            pick = cand[-1] if cand else ret[-1]
            ems.append(float(pick["forced_em"]))
            f1s.append(float(pick["forced_f1"]))
            stps.append(int(pick["step"]))
        if ems:
            results["fixed"].append(
                PolicyResult(
                    name=f"Fixed-{k}",
                    cost_lambda=float(k),
                    em=float(np.mean(ems)),
                    f1=float(np.mean(f1s)),
                    avg_steps=float(np.mean(stps)),
                    rollback_rate=0.0,
                )
            )

    # 3. Unsupervised IR utility threshold baseline (zero training)
    for thr in [0.10, 0.20, 0.30, 0.40, 0.50]:
        ems, f1s, stps = [], [], []
        for tr in trajectories:
            ret = sorted([s for s in tr["steps"] if s["step"] >= 1], key=lambda x: x["step"])
            if not ret:
                continue
            pick = ret[-1]
            for s in ret:
                if float((s.get("signals") or {}).get("unsupervised_utility", 0.0)) <= thr:
                    pick = s
                    break
            ems.append(float(pick["forced_em"]))
            f1s.append(float(pick["forced_f1"]))
            stps.append(int(pick["step"]))
        if ems:
            results["unsupervised_stop"].append(
                PolicyResult(
                    name=f"Unsup-IR (thr={thr:.2f})",
                    cost_lambda=thr,
                    em=float(np.mean(ems)),
                    f1=float(np.mean(f1s)),
                    avg_steps=float(np.mean(stps)),
                    rollback_rate=0.0,
                )
            )

    # 4. K-fold CV for learned RUOS-Binary (ablation) and RUOS-Rollback (proposed)
    actual_splits = min(n_splits, len(trajectories))
    if actual_splits >= 2:
        kf = KFold(n_splits=actual_splits, shuffle=True, random_state=42)
        indices = np.arange(len(trajectories))

        for enable_rb, key, label in [
            (False, "ruos_binary", "RUOS (Stop Only)"),
            (True, "ruos_rollback", "RUOS-Rollback (Ours)"),
        ]:
            for lam in lambdas:
                ems, f1s, stps, rbs = [], [], [], []
                for train_idx, test_idx in kf.split(indices):
                    train_tr = [trajectories[i] for i in train_idx]
                    test_tr = [trajectories[i] for i in test_idx]
                    ctrl = RUOSRollbackController(backend=backend)
                    ctrl.fit(train_tr)
                    for tr in test_tr:
                        em, f1, stp, rb = ctrl.replay_trajectory(
                            tr, cost_lambda=lam, enable_rollback=enable_rb
                        )
                        ems.append(em)
                        f1s.append(f1)
                        stps.append(stp)
                        rbs.append(float(rb))
                results[key].append(
                    PolicyResult(
                        name=f"{label} (λ={lam:.2f})",
                        cost_lambda=lam,
                        em=float(np.mean(ems)),
                        f1=float(np.mean(f1s)),
                        avg_steps=float(np.mean(stps)),
                        rollback_rate=float(np.mean(rbs)),
                    )
                )

    return results


def plot_pareto_curve(results: dict[str, list[PolicyResult]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=160)

    if results["fixed"]:
        ax.plot(
            [r.avg_steps for r in results["fixed"]],
            [r.em * 100 for r in results["fixed"]],
            marker="s",
            linestyle="--",
            color="#7F7F7F",
            label="Fixed-Step (t=1..T)",
        )
    if results["unsupervised_stop"]:
        ax.plot(
            [r.avg_steps for r in results["unsupervised_stop"]],
            [r.em * 100 for r in results["unsupervised_stop"]],
            marker="^",
            linestyle=":",
            color="#2CA02C",
            label="Unsupervised IR Utility",
        )
    if results["ruos_binary"]:
        ax.plot(
            [r.avg_steps for r in results["ruos_binary"]],
            [r.em * 100 for r in results["ruos_binary"]],
            marker="o",
            linewidth=2.0,
            color="#1F77B4",
            label="RUOS (Stop Only)",
        )
    if results["ruos_rollback"]:
        ax.plot(
            [r.avg_steps for r in results["ruos_rollback"]],
            [r.em * 100 for r in results["ruos_rollback"]],
            marker="*",
            markersize=9,
            linewidth=2.4,
            color="#D62728",
            label="RUOS-Rollback (Ours)",
        )
    if results["native"]:
        nat = results["native"][0]
        ax.scatter(
            [nat.avg_steps],
            [nat.em * 100],
            s=120,
            color="#FF7F0E",
            edgecolor="black",
            zorder=5,
            label=f"Native Agent ({nat.em*100:.1f}%, {nat.avg_steps:.2f} steps)",
        )

    ax.set_xlabel("Average Retrieval Calls per Question")
    ax.set_ylabel("Exact Match (%)")
    ax.set_title("Accuracy–Cost Pareto Frontier (Offline K-Fold Replay)")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
