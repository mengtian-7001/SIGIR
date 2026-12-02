from __future__ import annotations

import math
import re
from typing import Any


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "in", "on", "at",
    "to", "for", "of", "by", "with", "about", "as", "into", "like", "through", "after",
    "over", "between", "out", "against", "during", "without", "before", "under", "around",
    "among", "and", "or", "but", "if", "because", "while", "what", "which", "who", "whom",
    "whose", "where", "when", "why", "how", "did", "do", "does", "has", "have", "had",
    "from", "that", "this", "these", "those", "it", "its", "they", "their", "them", "he",
    "she", "his", "her", "both", "same", "also", "more", "most", "other", "such", "than",
}


def content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in toks if len(t) > 1 and t not in STOPWORDS}


def capitalized_entities(text: str) -> set[str]:
    spans = re.findall(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*\b", text)
    return {s.lower() for s in spans if s.lower() not in STOPWORDS}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def score_entropy(scores: list[float]) -> float:
    """Normalized entropy of softmax over Top-k retrieval scores (0 = sharp peak, 1 = flat/uncertain)."""
    if len(scores) <= 1:
        return 0.0
    max_s = max(scores)
    exps = [math.exp(s - max_s) for s in scores]
    total = sum(exps) + 1e-12
    probs = [e / total for e in exps]
    ent = -sum(p * math.log(p + 1e-12) for p in probs)
    return ent / math.log(len(scores))


def extract_step_signals(
    question: str,
    step_idx: int,
    query: str,
    retrieved_docs: list[dict[str, Any]],
    prev_queries: list[str],
    prev_doc_ids_by_step: list[set[str]],
    prev_scores_by_step: list[list[float]],
    prev_cum_evidence_text: str,
    prev_coverage: float,
) -> tuple[dict[str, float], str, float]:
    """Extract zero-LLM-cost IR-side & trajectory signals at retrieval step t >= 1.

    Returns:
        (feature_dict, updated_cum_evidence_text, updated_question_coverage)
    """
    scores = [float(d["score"]) for d in retrieved_docs]
    doc_ids = {str(d["doc_id"]) for d in retrieved_docs}
    step_text = "\n".join(f"{d['title']}. {d['text']}" for d in retrieved_docs)

    # 1. Retrieval score distribution signals
    top1 = scores[0] if scores else 0.0
    top2 = scores[1] if len(scores) > 1 else 0.0
    topk_mean = sum(scores) / len(scores) if scores else 0.0
    topk_std = (
        math.sqrt(sum((s - topk_mean) ** 2 for s in scores) / len(scores))
        if scores
        else 0.0
    )
    score_drop_1_k = (top1 - scores[-1]) / (abs(top1) + 1e-6) if scores else 0.0
    score_gap_1_2 = (top1 - top2) / (abs(top1) + 1e-6) if len(scores) > 1 else 0.0
    ent = score_entropy(scores)

    if prev_scores_by_step and prev_scores_by_step[-1]:
        prev_top1 = prev_scores_by_step[-1][0]
        prev_mean = sum(prev_scores_by_step[-1]) / len(prev_scores_by_step[-1])
        best_prev_top1 = max(s[0] for s in prev_scores_by_step if s)
    else:
        prev_top1 = top1
        prev_mean = topk_mean
        best_prev_top1 = top1

    delta_top1 = top1 - prev_top1
    delta_mean = topk_mean - prev_mean
    rel_to_best_top1 = top1 / (abs(best_prev_top1) + 1e-6)

    # 2. Novelty, redundancy & stagnation signals
    seen_before: set[str] = set().union(*prev_doc_ids_by_step) if prev_doc_ids_by_step else set()
    new_docs = doc_ids - seen_before
    doc_novelty_ratio = len(new_docs) / max(len(doc_ids), 1)
    jaccard_prev_docs = (
        jaccard(doc_ids, prev_doc_ids_by_step[-1]) if prev_doc_ids_by_step else 0.0
    )
    cum_unique_docs = float(len(seen_before | doc_ids))

    # 3. Query drift & loop signals
    q_orig_toks = content_tokens(question)
    q_curr_toks = content_tokens(query)
    query_sim_orig = jaccard(q_curr_toks, q_orig_toks)
    query_drift_orig = 1.0 - query_sim_orig
    if prev_queries:
        prev_q_toks = [content_tokens(pq) for pq in prev_queries]
        query_sim_prev = jaccard(q_curr_toks, prev_q_toks[-1])
        query_dup_max_sim = max(jaccard(q_curr_toks, pt) for pt in prev_q_toks)
    else:
        query_sim_prev = query_sim_orig
        query_dup_max_sim = 0.0

    # Bridge entity grounding: do entities in query_t appear in previously retrieved evidence?
    q_ents = capitalized_entities(query)
    prev_ev_ents = capitalized_entities(prev_cum_evidence_text) if prev_cum_evidence_text else set()
    bridge_entity_overlap = (
        len(q_ents & prev_ev_ents) / max(len(q_ents), 1) if prev_cum_evidence_text else 0.0
    )

    # 4. Question coverage & context pollution / noise signals
    new_cum_text = (prev_cum_evidence_text + "\n" + step_text).strip()
    cum_ev_toks = content_tokens(new_cum_text)
    step_ev_toks = content_tokens(step_text)
    q_coverage = len(q_orig_toks & cum_ev_toks) / max(len(q_orig_toks), 1)
    delta_q_coverage = q_coverage - prev_coverage

    q_ents_orig = capitalized_entities(question)
    q_ent_coverage = (
        len(q_ents_orig & capitalized_entities(new_cum_text)) / max(len(q_ents_orig), 1)
        if q_ents_orig
        else q_coverage
    )

    # Newly added non-question tokens vs step tokens (proxy for distraction/noise injection)
    prev_ev_toks = content_tokens(prev_cum_evidence_text) if prev_cum_evidence_text else set()
    newly_added_toks = step_ev_toks - prev_ev_toks
    new_relevant_toks = newly_added_toks & (q_orig_toks | q_curr_toks)
    noise_expansion_ratio = (
        (len(newly_added_toks) - len(new_relevant_toks)) / max(len(newly_added_toks), 1)
        if newly_added_toks
        else 0.0
    )

    # Effective marginal utility proxy (unsupervised heuristic baseline feature)
    # High when new docs bring new question coverage with strong retrieval score; low/negative on drift
    unsupervised_utility = (
        0.4 * delta_q_coverage
        + 0.3 * doc_novelty_ratio * (1.0 - ent)
        + 0.3 * max(0.0, 1.0 - query_dup_max_sim) * rel_to_best_top1
    )

    features = {
        "step_idx": float(step_idx),
        "top1_score": top1,
        "topk_mean_score": topk_mean,
        "topk_std_score": topk_std,
        "score_drop_1_k": score_drop_1_k,
        "score_gap_1_2": score_gap_1_2,
        "score_entropy": ent,
        "delta_top1_score": delta_top1,
        "delta_mean_score": delta_mean,
        "rel_to_best_top1": rel_to_best_top1,
        "doc_novelty_ratio": doc_novelty_ratio,
        "jaccard_prev_docs": jaccard_prev_docs,
        "cum_unique_docs": cum_unique_docs,
        "query_drift_orig": query_drift_orig,
        "query_sim_prev": query_sim_prev,
        "query_dup_max_sim": query_dup_max_sim,
        "bridge_entity_overlap": bridge_entity_overlap,
        "q_coverage": q_coverage,
        "delta_q_coverage": delta_q_coverage,
        "q_ent_coverage": q_ent_coverage,
        "noise_expansion_ratio": noise_expansion_ratio,
        "context_char_len": float(len(new_cum_text)),
        "unsupervised_utility": unsupervised_utility,
    }
    return features, new_cum_text, q_coverage
