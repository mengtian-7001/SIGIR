from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any


@dataclass
class QAExample:
    qid: str
    dataset: str
    question: str
    answers: list[str]
    gold_titles: list[str]


@dataclass
class Document:
    doc_id: str
    title: str
    text: str


def _make_doc_id(title: str, text: str) -> str:
    h = hashlib.md5(f"{title}||{text[:200]}".encode("utf-8")).hexdigest()[:12]
    return f"doc_{h}"


def load_hotpotqa(
    split: str = "validation",
    num_samples: int = 200,
    seed: int = 42,
    corpus_limit: int | None = None,
) -> tuple[list[QAExample], list[Document]]:
    """Load HotpotQA (distractor config) and build a unified passage corpus from the split.

    Building the corpus from the full split (~60k-70k passages) makes BM25 retrieval
    genuinely challenging (not trivial 10-passage reading) while fitting in <500 MB RAM.
    """
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)

    docs_map: dict[str, Document] = {}
    all_examples: list[QAExample] = []

    for row in ds:
        titles = row["context"]["title"]
        sentences_list = row["context"]["sentences"]
        for title, sents in zip(titles, sentences_list):
            text = " ".join(sents).strip()
            if not text:
                continue
            doc_id = _make_doc_id(title, text)
            if doc_id not in docs_map:
                docs_map[doc_id] = Document(doc_id=doc_id, title=title, text=text)

        supp_titles = list(dict.fromkeys(row["supporting_facts"]["title"]))
        all_examples.append(
            QAExample(
                qid=str(row["id"]),
                dataset="hotpotqa",
                question=row["question"].strip(),
                answers=[row["answer"].strip()],
                gold_titles=supp_titles,
            )
        )

    rng = random.Random(seed)
    indices = list(range(len(all_examples)))
    rng.shuffle(indices)
    selected = [all_examples[i] for i in indices[:num_samples]]

    corpus = list(docs_map.values())
    if corpus_limit is not None and len(corpus) > corpus_limit:
        # Always preserve gold docs for selected examples + random distractors up to corpus_limit
        needed_titles = {t for ex in selected for t in ex.gold_titles}
        kept = [d for d in corpus if d.title in needed_titles]
        others = [d for d in corpus if d.title not in needed_titles]
        rng.shuffle(others)
        corpus = kept + others[: max(0, corpus_limit - len(kept))]

    return selected, corpus


def load_musique(
    split: str = "validation",
    num_samples: int = 200,
    seed: int = 42,
    corpus_limit: int | None = None,
) -> tuple[list[QAExample], list[Document]]:
    """Load MuSiQue (answerable multi-hop questions) and build a unified passage corpus."""
    from datasets import load_dataset

    ds = load_dataset("bdsaglam/musique", split=split)

    docs_map: dict[str, Document] = {}
    all_examples: list[QAExample] = []

    for row in ds:
        if not row.get("answerable", True):
            continue
        gold_titles: list[str] = []
        for para in row.get("paragraphs", []):
            title = str(para.get("title", "")).strip()
            text = str(para.get("paragraph_text", "")).strip()
            if not text:
                continue
            doc_id = _make_doc_id(title, text)
            if doc_id not in docs_map:
                docs_map[doc_id] = Document(doc_id=doc_id, title=title, text=text)
            if para.get("is_supporting"):
                gold_titles.append(title)

        answers = [str(row["answer"]).strip()]
        for alias in row.get("answer_aliases") or []:
            alias_s = str(alias).strip()
            if alias_s and alias_s not in answers:
                answers.append(alias_s)

        all_examples.append(
            QAExample(
                qid=str(row["id"]),
                dataset="musique",
                question=str(row["question"]).strip(),
                answers=answers,
                gold_titles=list(dict.fromkeys(gold_titles)),
            )
        )

    rng = random.Random(seed)
    indices = list(range(len(all_examples)))
    rng.shuffle(indices)
    selected = [all_examples[i] for i in indices[:num_samples]]

    corpus = list(docs_map.values())
    if corpus_limit is not None and len(corpus) > corpus_limit:
        needed_titles = {t for ex in selected for t in ex.gold_titles}
        kept = [d for d in corpus if d.title in needed_titles]
        others = [d for d in corpus if d.title not in needed_titles]
        rng.shuffle(others)
        corpus = kept + others[: max(0, corpus_limit - len(kept))]

    return selected, corpus


def load_synthetic_dataset(num_samples: int = 30, seed: int = 42) -> tuple[list[QAExample], list[Document]]:
    """Offline synthetic multi-hop benchmark for zero-network smoke tests."""
    rng = random.Random(seed)
    cities = ["Zurich", "Kyoto", "Lisbon", "Oslo", "Vienna", "Montreal", "Prague", "Dublin"]
    founders = ["Alice Weber", "Kenji Sato", "Maria Silva", "Erik Solberg", "Clara Novak", "Liam Byrne"]
    labs = [f"Institute Alpha-{i}" for i in range(num_samples)]
    projects = [f"Project Orion-{i}" for i in range(num_samples)]

    examples: list[QAExample] = []
    corpus: list[Document] = []

    for i in range(num_samples):
        proj = projects[i]
        lab = labs[i]
        founder = founders[i % len(founders)]
        city = cities[i % len(cities)]
        d1_title = f"{proj}"
        d1_text = f"{proj} is an international research initiative coordinated by {lab} since 2019."
        d2_title = f"{lab}"
        d2_text = f"{lab} was founded by {founder} and has its headquarters in {city}. GOLD_FACT: {city}."
        d3_title = f"Distractor Report {i}"
        d3_text = (
            f"A separate commercial program related to {proj} briefly operated in Distractor City {i} "
            f"with unrelated staff and conflicting archival notes."
        )

        for title, text in [(d1_title, d1_text), (d2_title, d2_text), (d3_title, d3_text)]:
            corpus.append(Document(doc_id=_make_doc_id(title, text), title=title, text=text))

        examples.append(
            QAExample(
                qid=f"syn_{i}",
                dataset="synthetic",
                question=f"In which city is the organization that coordinates {proj} headquartered?",
                answers=[city],
                gold_titles=[d1_title, d2_title],
            )
        )

    rng.shuffle(corpus)
    return examples, corpus


def load_benchmark(
    name: str,
    split: str = "validation",
    num_samples: int = 200,
    seed: int = 42,
    corpus_limit: int | None = None,
) -> tuple[list[QAExample], list[Document]]:
    key = name.lower().strip()
    if key == "hotpotqa":
        return load_hotpotqa(split=split, num_samples=num_samples, seed=seed, corpus_limit=corpus_limit)
    if key == "musique":
        return load_musique(split=split, num_samples=num_samples, seed=seed, corpus_limit=corpus_limit)
    if key == "synthetic":
        return load_synthetic_dataset(num_samples=num_samples, seed=seed)
    raise ValueError(f"Unsupported dataset: {name}. Choose from: hotpotqa, musique, synthetic.")
