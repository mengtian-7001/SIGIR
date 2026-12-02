# SIGIR 2027 — Experiment A: RUOS-Rollback

**Retrieval-Utility Optimal Stopping & Evidence Rollback for Black-Box Agentic Search**

## Overview
This repository implements the Pilot diagnostic pipeline and lightweight optimal stopping + rollback controller for black-box API search agents:
- **Zero-LLM-cost IR state signals** (`src/signals.py`): BM25 score distribution, score drop & entropy, document novelty, query drift/duplication, bridge-entity grounding, and question coverage delta.
- **Persistent SQLite LLM cache** (`src/llm_client.py`): every OpenAI-compatible API call is cached on disk and never paid twice.
- **Per-step trajectory collector & Pilot diagnostics** (`scripts/run_pilot.py`): measures *Redundant Search Rate*, *Context Pollution Rate*, *Premature Stop Rate*, *Oracle Stop+Rollback Upper Bound*, and per-signal AUROC.
- **RUOS-Rollback Controller** (`scripts/eval_controller.py`): K-fold cross-validated offline replay comparing Native Agent, Fixed-Step, Unsupervised IR Stopping, Binary RUOS, and RUOS-Rollback (`Continue / Stop / Rollback & Stop`) with Accuracy–Cost Pareto frontiers.

## Quickstart

### 1. Configure API credentials
```bash
cp .env.example .env
# Edit .env with your LLM_API_KEY, LLM_BASE_URL, and LLM_MODEL
```

### 2. Run Pilot diagnostics (HotpotQA / MuSiQue)
```bash
# Offline zero-cost smoke test
.venv/bin/python scripts/run_pilot.py --dataset synthetic --num-samples 30 --mock

# Real Pilot on HotpotQA (200 questions)
.venv/bin/python scripts/run_pilot.py --dataset hotpotqa --num-samples 200 --workers 4

# Real Pilot on MuSiQue (200 questions)
.venv/bin/python scripts/run_pilot.py --dataset musique --num-samples 200 --workers 4
```

### 3. Evaluate RUOS-Rollback Policy & Pareto Curve (zero extra API cost)
```bash
.venv/bin/python scripts/eval_controller.py \
  --trajectories outputs/pilot_hotpotqa_<model>_n200/trajectories.jsonl \
  --backend linear
```
