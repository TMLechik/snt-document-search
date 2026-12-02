import argparse
from pathlib import Path

from snt_search.chunks import load_chunks
from snt_search.evaluation.labels import load_questions
from snt_search.evaluation.retrieval import evaluate_retrieval
from snt_search.search.bm25 import search


def main() -> None:
    parser = argparse.ArgumentParser(description="Оценка Recall@5 для BM25.")
    parser.add_argument("corpus", type=Path, help="Путь к chunks.jsonl")
    parser.add_argument("questions", type=Path, help="Путь к JSONL с разметкой")
    args = parser.parse_args()

    try:
        corpus = load_chunks(args.corpus)
        questions = load_questions(args.questions)
        metrics = evaluate_retrieval(questions, lambda query: search(corpus, query, top_k=5))
    except (OSError, ValueError) as error:
        parser.exit(2, f"Ошибка оценки: {error}\n")

    print(f"Отвечаемых вопросов: {metrics['answerable']}")
    print(f"Вопросов без ответа: {metrics['unanswerable']}")
    recall = metrics["recall_at_5"]
    print(f"Recall@5: {recall:.6f}" if recall is not None else "Recall@5: —")


if __name__ == "__main__":
    main()
