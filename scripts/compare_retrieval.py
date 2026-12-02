import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from snt_search.chunks import LOCAL_RESULTS_DIR, load_chunks
from snt_search.evaluation.labels import load_questions
from snt_search.evaluation.retrieval import evidence_ranks
from snt_search.search.bm25 import B, K1
from snt_search.search.hybrid import CANDIDATE_DEPTH, RRF_K
from snt_search.search.reranker import RERANK_MAX_TOKENS, RERANKER_MODEL

from .retrieval_options import add_encoder_options, add_reranker_options, make_searches


MODES = ("bm25", "dense", "hybrid", "rerank")
OUTPUT_DIR = LOCAL_RESULTS_DIR / "evaluation" / "private"


def describe(record: dict) -> dict:
    return {
        "source_id": record["source_id"],
        "source_type": record["source_type"],
        "coordinates": record["coordinates"],
    }


def measure_latency(searches, questions, rows, rounds):
    elapsed = {mode: [] for mode in MODES}
    for iteration in range(rounds):
        for index, question in enumerate(questions):
            rotation = (iteration + index) % len(MODES)
            for mode in MODES[rotation:] + MODES[:rotation]:
                start = time.perf_counter_ns()
                hits = searches[mode](question["question"])
                elapsed[mode].append((time.perf_counter_ns() - start) / 1e6)
                expected = rows[index]["top5"][mode]
                if [hit["chunk_id"] for hit in hits] != [hit["chunk_id"] for hit in expected]:
                    raise ValueError(f"Порядок {mode} изменился для {question['question_id']}.")
    return elapsed


def summarize(rows, elapsed, indices):
    return {
        mode: {
            "recall_at_4": statistics.fmean(
                sum(r["rank"] is not None and r["rank"] <= 4 for r in rows[i]["evidence"][mode])
                / len(rows[i]["evidence"][mode])
                for i in indices
            ),
            "recall_at_5": statistics.fmean(
                sum(r["rank"] is not None for r in rows[i]["evidence"][mode])
                / len(rows[i]["evidence"][mode])
                for i in indices
            ),
            "median_ms": statistics.median(
                time_ms for i, time_ms in enumerate(elapsed[mode]) if i % len(rows) in indices
            ),
        }
        for mode in MODES
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение BM25, E5, RRF и BGE после прогрева.")
    parser.add_argument("corpus", type=Path)
    parser.add_argument("questions", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    add_encoder_options(parser)
    add_reranker_options(parser)
    args = parser.parse_args()
    if args.rounds < 1 or args.rerank_top_n < 5:
        parser.error("Нужны положительное число повторов и не менее пяти кандидатов RRF.")

    corpus = load_chunks(args.corpus)
    questions = load_questions(args.questions)
    answerable = [q for q in questions if q["evidence"]]
    if not answerable:
        parser.error("В выборке нет отвечаемых вопросов.")

    import torch
    import transformers

    def input_hashes():
        return {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in (("corpus", args.corpus), ("questions", args.questions))
        }

    rerank_device = args.rerank_device or args.device
    settings = {
        "sha256": input_hashes(),
        "bm25": {"k1": K1, "b": B},
        "e5": {"model": args.model, "device": args.device,
               "batch_size": args.batch_size, "max_tokens": args.max_tokens},
        "rrf": {"k": RRF_K, "depth_per_method": CANDIDATE_DEPTH, "top_n": args.rerank_top_n},
        "bge": {"model": RERANKER_MODEL, "device": rerank_device,
                "batch_size": args.rerank_batch_size, "max_tokens": RERANK_MAX_TOKENS,
                "dtype": "fp16" if rerank_device == "cuda" else "fp32"},
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name() if "cuda" in (args.device, rerank_device) else None,
        "rounds": args.rounds,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "comparison_settings.json").write_text(
        json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    searches = make_searches(corpus, MODES, args)
    timed = {
        "bm25": lambda query: searches["bm25"](query, top_k=5),
        "dense": lambda query: searches["dense"](query, top_k=5),
        "hybrid": lambda query: searches["hybrid"](query, top_k=args.rerank_top_n)[:5],
        "rerank": lambda query: searches["rerank"](query, top_k=5),
    }

    # The first full pass captures rankings and warms both models before timing.
    rows = []
    for q in answerable:
        kinds = {e["source_type"] for e in q["evidence"]}
        row = {
            "question_id": q["question_id"],
            "source": next(iter(kinds)) if len(kinds) == 1 else "mixed",
            "evidence": {},
            "top5": {},
        }
        for mode, search in timed.items():
            hits = search(q["question"])
            row["evidence"][mode] = [
                {**describe(locator), "rank": rank}
                for locator, rank in evidence_ranks(q["evidence"], hits)
            ]
            row["top5"][mode] = [
                {**describe(hit), "chunk_id": hit["chunk_id"], "score": hit["score"]}
                for hit in hits
            ]
        rows.append(row)

    print(f"Прогрев завершён. Начинаются замеры на {len(answerable)} вопросах.", flush=True)
    elapsed = measure_latency(timed, answerable, rows, args.rounds)
    groups = {"all": set(range(len(rows)))}
    for index, row in enumerate(rows):
        groups.setdefault(row["source"], set()).add(index)
    summary = {
        kind: {"questions": len(indices), "methods": summarize(rows, elapsed, indices)}
        for kind, indices in groups.items()
    }
    if input_hashes() != settings["sha256"]:
        raise ValueError("Корпус или выборка изменились во время прогона.")
    report = {
        "questions_without_answer": len(questions) - len(answerable),
        "corpus_chunks": len(corpus),
        "settings": settings,
        "summary": summary,
    }
    output = OUTPUT_DIR / "comparison_results.json"
    output.write_text(
        json.dumps({**report, "per_question": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Результаты: {output}")


if __name__ == "__main__":
    main()
