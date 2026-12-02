from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from src.datasets import QAExample
from src.metrics import best_em_f1
from src.retriever import LocalBM25Retriever
from src.signals import extract_step_signals


AGENT_SYSTEM_PROMPT = """You are a multi-hop search agent. You answer factual questions by iteratively searching a Wikipedia passage index.
At each turn, output your brief reasoning followed by EITHER:
SEARCH: <concise keyword search query>
OR:
ANSWER: <short, exact final answer>

Rules:
- Keep SEARCH queries concise (3-10 words) and focused on one missing fact or bridge entity at a time.
- When you have enough evidence to answer accurately, output ANSWER: followed by ONLY the short answer (a name, date, yes/no, or short phrase).
- Never output both SEARCH and ANSWER in the same turn."""

FORCED_ANSWER_SYSTEM_PROMPT = """You are a precise QA reader. Given a question and retrieved evidence passages, output ONLY the short final answer (a name, date, yes/no, or concise phrase). Do not add explanations."""


@dataclass
class StepRecord:
    step: int  # 0 = before retrieval, 1..T = after retrieval step t
    query: str | None
    thought: str
    native_action: str  # "SEARCH", "ANSWER", "MAX_STEPS", "FORCED_CONT"
    retrieved_docs: list[dict[str, Any]]
    signals: dict[str, float]
    forced_answer: str
    forced_em: float
    forced_f1: float
    gold_title_recall: float
    step_prompt_tokens: int
    step_completion_tokens: int


@dataclass
class TrajectoryRecord:
    qid: str
    dataset: str
    question: str
    gold_answers: list[str]
    gold_titles: list[str]
    native_stop_step: int
    native_answer: str
    native_em: float
    native_f1: float
    total_prompt_tokens: int
    total_completion_tokens: int
    steps: list[StepRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_agent_output(text: str) -> tuple[str, str, str]:
    """Parse (thought, action, payload) from agent LLM response."""
    search_match = re.search(r"(?:^|\n)\s*SEARCH\s*:\s*(.+)", text, flags=re.IGNORECASE)
    answer_match = re.search(r"(?:^|\n)\s*ANSWER\s*:\s*(.+)", text, flags=re.IGNORECASE)

    if answer_match and (not search_match or answer_match.start() < search_match.start()):
        thought = text[: answer_match.start()].strip()
        payload = answer_match.group(1).strip().splitlines()[0].strip()
        return thought, "ANSWER", payload

    if search_match:
        thought = text[: search_match.start()].strip()
        payload = search_match.group(1).strip().splitlines()[0].strip()
        payload = payload.strip("\"'`")
        return thought, "SEARCH", payload

    # Fallback: treat last non-empty line as answer
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    fallback = lines[-1] if lines else ""
    return text.strip(), "ANSWER", fallback


def format_evidence(history_docs: list[tuple[int, str, list[dict[str, Any]]]]) -> str:
    if not history_docs:
        return "(No evidence retrieved yet.)"
    blocks: list[str] = []
    for step_idx, query, docs in history_docs:
        doc_lines = []
        for d in docs:
            snippet = d["text"][:450].replace("\n", " ")
            doc_lines.append(f"  - [{d['title']}] (score={d['score']:.2f}): {snippet}")
        blocks.append(f"[Step {step_idx} Retrieval | Query: {query}]\n" + "\n".join(doc_lines))
    return "\n\n".join(blocks)


def compute_gold_title_recall(seen_titles: set[str], gold_titles: list[str]) -> float:
    if not gold_titles:
        return 0.0
    norm_seen = {t.lower().strip() for t in seen_titles}
    norm_gold = {t.lower().strip() for t in gold_titles}
    return len(norm_seen & norm_gold) / len(norm_gold)


def run_trajectory(
    example: QAExample,
    llm_client: Any,
    retriever: LocalBM25Retriever,
    max_steps: int = 5,
    top_k: int = 5,
    probe_every_step: bool = True,
    continue_after_wrong_stop: bool = True,
) -> TrajectoryRecord:
    """Run a multi-turn search agent and collect full step-by-step trajectory + forced-answer probes."""
    steps: list[StepRecord] = []
    history_docs: list[tuple[int, str, list[dict[str, Any]]]] = []
    prev_queries: list[str] = []
    prev_doc_ids_by_step: list[set[str]] = []
    prev_scores_by_step: list[list[float]] = []
    seen_titles: set[str] = set()
    cum_evidence_text = ""
    prev_coverage = 0.0

    total_prompt_tokens = 0
    total_completion_tokens = 0

    def get_forced_answer(evidence_str: str) -> tuple[str, int, int]:
        user_msg = (
            f"Question: {example.question}\n\n"
            f"Evidence so far:\n{evidence_str}\n\n"
            "Respond ONLY with the short final answer."
        )
        resp = llm_client.chat(
            [
                {"role": "system", "content": FORCED_ANSWER_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=64,
        )
        ans = resp.text.strip().splitlines()[0].strip() if resp.text.strip() else ""
        ans = re.sub(r"^(?:ANSWER|Final Answer)\s*:\s*", "", ans, flags=re.IGNORECASE).strip()
        return ans, resp.prompt_tokens, resp.completion_tokens

    # Step 0: Zero-retrieval probe ("when to retrieve")
    if probe_every_step:
        ans0, pt0, ct0 = get_forced_answer("(No evidence retrieved yet.)")
        em0, f10 = best_em_f1(ans0, example.answers)
        steps.append(
            StepRecord(
                step=0,
                query=None,
                thought="",
                native_action="INIT",
                retrieved_docs=[],
                signals={"step_idx": 0.0},
                forced_answer=ans0,
                forced_em=em0,
                forced_f1=f10,
                gold_title_recall=0.0,
                step_prompt_tokens=pt0,
                step_completion_tokens=ct0,
            )
        )

    native_stopped = False
    native_stop_step = max_steps
    native_answer = ""
    native_em = 0.0
    native_f1 = 0.0

    for step_idx in range(1, max_steps + 1):
        ev_str = format_evidence(history_docs)
        force_note = (
            "\n\n[FORCE_SEARCH_MODE: Do NOT output ANSWER yet. You must output a new SEARCH: query "
            "to gather missing or verifying evidence.]"
            if native_stopped
            else ""
        )
        user_msg = (
            f"Question: {example.question}\n\n"
            f"Evidence so far:\n{ev_str}\n\n"
            f"Turn {step_idx}/{max_steps}. Decide whether to SEARCH again or give the final ANSWER.{force_note}"
        )
        resp = llm_client.chat(
            [
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=256,
        )
        thought, action, payload = parse_agent_output(resp.text)

        if not native_stopped:
            total_prompt_tokens += resp.prompt_tokens
            total_completion_tokens += resp.completion_tokens

        # Handle native stop
        if action == "ANSWER" and not native_stopped:
            native_stopped = True
            native_stop_step = step_idx - 1  # number of retrievals already performed
            native_answer = payload
            native_em, native_f1 = best_em_f1(native_answer, example.answers)

            # Update previous step's native_action marker if present
            if steps and steps[-1].step == native_stop_step:
                steps[-1].native_action = "ANSWER"

            # Stop early unless we want to measure premature-stop recovery on wrong native answers
            if not (continue_after_wrong_stop and native_em < 1.0):
                break

            # Re-prompt in forced search mode to check if additional search could have fixed the error
            retry_msg = (
                f"Question: {example.question}\n\n"
                f"Evidence so far:\n{ev_str}\n\n"
                f"Turn {step_idx}/{max_steps}. [FORCE_SEARCH_MODE: Your previous evidence may be incomplete. "
                "Output ONLY a new concise SEARCH: query to find missing facts.]"
            )
            resp = llm_client.chat(
                [
                    {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                    {"role": "user", "content": retry_msg},
                ],
                max_tokens=128,
            )
            thought, action, payload = parse_agent_output(resp.text)
            if action != "SEARCH" or not payload:
                break

        if action != "SEARCH" or not payload:
            break

        # Execute retrieval
        retrieved = retriever.search(payload, top_k=top_k)
        docs_dicts = [
            {
                "doc_id": d.doc_id,
                "title": d.title,
                "text": d.text,
                "score": d.score,
                "rank": d.rank,
            }
            for d in retrieved
        ]
        signals, cum_evidence_text, prev_coverage = extract_step_signals(
            question=example.question,
            step_idx=step_idx,
            query=payload,
            retrieved_docs=docs_dicts,
            prev_queries=prev_queries,
            prev_doc_ids_by_step=prev_doc_ids_by_step,
            prev_scores_by_step=prev_scores_by_step,
            prev_cum_evidence_text=cum_evidence_text,
            prev_coverage=prev_coverage,
        )

        prev_queries.append(payload)
        prev_doc_ids_by_step.append({d["doc_id"] for d in docs_dicts})
        prev_scores_by_step.append([d["score"] for d in docs_dicts])
        for d in docs_dicts:
            seen_titles.add(d["title"])
        history_docs.append((step_idx, payload, docs_dicts))

        new_ev_str = format_evidence(history_docs)
        if probe_every_step or step_idx == max_steps:
            f_ans, _, _ = get_forced_answer(new_ev_str)
            f_em, f_f1 = best_em_f1(f_ans, example.answers)
        else:
            f_ans, f_em, f_f1 = "", 0.0, 0.0

        gold_rec = compute_gold_title_recall(seen_titles, example.gold_titles)
        steps.append(
            StepRecord(
                step=step_idx,
                query=payload,
                thought=thought,
                native_action="FORCED_CONT" if native_stopped else "SEARCH",
                retrieved_docs=docs_dicts,
                signals=signals,
                forced_answer=f_ans,
                forced_em=f_em,
                forced_f1=f_f1,
                gold_title_recall=gold_rec,
                step_prompt_tokens=resp.prompt_tokens,
                step_completion_tokens=resp.completion_tokens,
            )
        )

    # If agent never output ANSWER within max_steps, use the final step's forced answer
    if not native_stopped:
        native_stop_step = len([s for s in steps if s.step > 0])
        if steps:
            native_answer = steps[-1].forced_answer
            native_em = steps[-1].forced_em
            native_f1 = steps[-1].forced_f1
            steps[-1].native_action = "MAX_STEPS"

    return TrajectoryRecord(
        qid=example.qid,
        dataset=example.dataset,
        question=example.question,
        gold_answers=example.answers,
        gold_titles=example.gold_titles,
        native_stop_step=native_stop_step,
        native_answer=native_answer,
        native_em=native_em,
        native_f1=native_f1,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        steps=steps,
    )
