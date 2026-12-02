import argparse
from pathlib import Path

from snt_search.chunks import load_chunks
from snt_search.evaluation.labels import load_questions
from snt_search.evaluation.retrieval import evaluate_retrieval

from .retrieval_options import add_encoder_options, add_reranker_options, make_searches


def main() -> None:
    parser = argparse.ArgumentParser(description="Оценка Recall@5 для поиска и переранжирования.")
    parser.add_argument("corpus", type=Path, help="Путь к chunks.jsonl")
    parser.add_argument("questions", type=Path, help="Путь к JSONL с разметкой")
    parser.add_argument(
        "--mode", choices=("bm25", "dense", "hybrid", "rerank", "both", "all"), default="bm25"
    )
    add_encoder_options(parser)
    add_reranker_options(parser)
    args = parser.parse_args()

    try:
        corpus = load_chunks(args.corpus)
        questions = load_questions(args.questions)
        modes = {
            "both": ("bm25", "dense"),
            "all": ("bm25", "dense", "hybrid"),
        }.get(args.mode, (args.mode,))
        searches = make_searches(corpus, modes, args)
        results = {
            mode: evaluate_retrieval(questions, search) for mode, search in searches.items()
        }
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Ошибка оценки: {error}\n")

    for mode, metrics in results.items():
        if args.mode != "bm25":
            print(f"Метод: {mode.upper()}")
        print(f"Отвечаемых вопросов: {metrics['answerable']}")
        print(f"Вопросов без ответа: {metrics['unanswerable']}")
        recall = metrics["recall_at_5"]
        print(f"Recall@5: {recall:.6f}" if recall is not None else "Recall@5: —")


if __name__ == "__main__":
    main()
