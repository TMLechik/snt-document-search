import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp

from snt_search.chunks import LOCAL_RESULTS_DIR, load_chunks
from snt_search.evaluation.answers import evaluate_answer, review_template
from snt_search.evaluation.labels import load_questions
from snt_search.rag.ollama import make_ollama_generator

from .answer_options import add_answer_options, answer_settings
from .retrieval_options import add_encoder_options, add_reranker_options, make_searches


RUN_ROOT = LOCAL_RESULTS_DIR / "evaluation" / "private" / "rag_dev"


def main() -> None:
    parser = argparse.ArgumentParser(description="Локальный прогон RAG с ручной проверкой ответов.")
    parser.add_argument("corpus", type=Path)
    parser.add_argument("questions", type=Path)
    parser.add_argument("--question-id", action="append", required=True, help="ID примера из JSONL")
    parser.add_argument("--mode", choices=("bm25", "dense", "hybrid", "rerank"), default="dense")
    add_encoder_options(parser)
    add_reranker_options(parser)
    add_answer_options(parser)
    args = parser.parse_args()

    try:
        settings = answer_settings(args)
        by_id = {q["question_id"]: q for q in load_questions(args.questions)}
        ids = args.question_id
        if len(set(ids)) != len(ids) or any(question_id not in by_id for question_id in ids):
            raise ValueError("Укажи уникальные ID вопросов из переданной разметки.")
        cases = [by_id[question_id] for question_id in ids]
        search = make_searches(load_chunks(args.corpus), (args.mode,), args)[args.mode]
        generate = make_ollama_generator(settings)
        inputs = {
            role: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for role, path in (("corpus", args.corpus), ("questions", args.questions))
        }
        rows = [evaluate_answer(case, search, generate, settings.context_chunks) for case in cases]
        RUN_ROOT.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix="run-", dir=RUN_ROOT))
        report = {
            "inputs": inputs,
            "generation": asdict(settings),
            "search": {
                name: getattr(args, name) for name in (
                    "mode", "model", "device", "batch_size", "max_tokens",
                    "rerank_top_n", "rerank_batch_size", "rerank_device",
                )
            },
            "results": rows,
        }
        for name, value in (
            ("results.json", report),
            ("manual_review.json", [review_template(question_id) for question_id in ids]),
        ):
            (run_dir / name).write_text(
                json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Ошибка прогона RAG: {error}\n")

    for row in rows:
        retrieval = row["retrieval"]
        coverage = f"{retrieval['covered']}/{retrieval['required']}" if retrieval["required"] else "—"
        print(
            f"{row['question_id']} | статус {row['answer']['status']} | "
            f"свидетельства {coverage} | ID цитат {row['citation_ids_check']}"
        )
    print(f"Локальные результаты и шаблон проверки: {run_dir}")
    if any(row["answer"]["status"] == "model_error" for row in rows):
        parser.exit(2)


if __name__ == "__main__":
    main()
