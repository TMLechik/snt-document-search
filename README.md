# snt-document-search

Сервис ищет по реальному [уставу СНТ](documents/regulation/Ustav.pdf) и
[расшифровке собрания за 2026 год](documents/transcript_of_meetings/2026/audio.txt).
Он отвечает с цитатами, объясняет, каких сведений не хватает, и сверяет
правила устава с тем, что прозвучало на собрании.

- **Поиск** использует BM25 и multilingual E5, объединение выдачи через RRF и переранжирование BGE. Модели поиска работают через PyTorch и Transformers.
- **Ответы и сверка** используют локальную Qwen через Ollama и LangChain. Агентная сверка работает на LangGraph.
- **Доступ и проверка** включают FastAPI и CLI для поиска и ответов, MCP для локального поиска, LLM-as-a-Judge для оценки и Langfuse для трассировки.

## Решённые задачи

| Проблема | Решение | Подтверждённый результат |
|---|---|---|
| Вопрос сформулирован другими словами | Семантический поиск multilingual E5 | При переходе с BM25 на E5 **Recall@4 вырос с 62,50% до 90,63% (+28,13 п. п.)**, а медиана поиска снизилась **с 22,44 до 10,29 мс (≈ −54%)**. Один сравнительный замер на 32 отвечаемых вопросах из 34. E5 работал на CUDA с кэшем векторов корпуса. [Условия замера](docs/evaluation.md#поиск-на-отладочной-выборке) |
| Ответ модели нужно подтвердить | RAG возвращает цитату с координатами в оригинале или объясняет, каких сведений не хватает | Ручная проверка подтвердила ответ о месте регистрации СНТ и обоснованный отказ на вопрос о кадастровом номере. [Примеры и разбор ошибок](docs/evaluation.md#ответы-с-цитатами) |
| Для сверки нужны свидетельства из двух источников | Агент на LangGraph формулирует поисковые запросы. Если в вопросе назван пункт устава, поиск по уставу ограничивается этим пунктом, а промпт требует проверить, есть ли в нём прямое правило. Langfuse показывает вызовы и их длительность | На шести вопросах агент нашёл все эталонные свидетельства в **5 из 6** случаев, фиксированная сверка — в **3 из 6**. Корректные выводы получили в 2 из 6 и 3 из 6 случаев соответственно. [Сравнение режимов и задержки](docs/evaluation.md#сверка-устава-и-собрания) |

В **итоговой проверке E5** Recall@4 и Recall@5 составили **по 92,86%** на **14 отвечаемых вопросах из 18**. [Разметка](evaluation/snt/held_out.jsonl) · [Подробный отчёт и воспроизведение](docs/evaluation.md#итоговая-проверка-e5).

## Запуск через Docker Compose

Команды выполняются из корня проекта в PowerShell. На Windows используй Docker Desktop с Linux-контейнерами и WSL 2.

**CPU**

```powershell
docker compose up --build
```

**NVIDIA GPU**

```powershell
docker compose -f compose.yaml -f compose.gpu.yaml up --build
```

В GPU-режиме ускоряется Ollama, а E5 работает на CPU. Для Windows нужен драйвер NVIDIA с поддержкой WSL 2. [Поддержка GPU в Docker Desktop](https://docs.docker.com/desktop/features/gpu/).

При первом запуске Compose скачивает образы и веса E5 и `qwen3:4b`, собирает корпус из обоих документов и строит индекс. API стартует после подготовки. Веса и индекс сохраняются в именованных томах.

Открой [Swagger UI](http://127.0.0.1:8000/docs). Для проверки ответа раскрой `POST /answer`, нажми **Try it out**, вставь JSON и нажми **Execute**. В ответе будет текст и координаты цитаты или объяснение, каких данных не хватает.

```json
{"query":"Какой район и область названы в пункте 1.2 местом государственной регистрации СНТ?","source":"pdf"}
```

Поиск без генерации доступен через `POST /search`. Эти команды показывают состояние сервисов и журнал запуска.

```powershell
docker compose ps -a
docker compose logs prepare ollama-model ollama api
```

## Команды в Docker

Выполни команды в PowerShell при запущенном Compose. `docker compose exec -T api` запускает команду внутри сервиса `api` без интерактивного терминала, а `python -X utf8` включает режим UTF-8. В примерах `$corpus` и `$labels` указывают на пути внутри контейнера, а `$question` берётся из опубликованного примера `cmp-01`.

```powershell
$corpus = '/app/local_results/snt/chunks.jsonl'
$labels = '/app/evaluation/snt'
$question = (Get-Content -Encoding UTF8 .\evaluation\snt\comparison.jsonl -TotalCount 1 | ConvertFrom-Json).question
```

### Поиск и сверка

| Задача | Команда |
|---|---|
| Поиск фрагментов | `docker compose exec -T api python -X utf8 -m scripts.search_bm25 $corpus 'ремонт дорог' --mode dense --source transcript --top-k 3` |
| Ответ с цитатой | `docker compose exec -T api python -X utf8 -m scripts.search_bm25 $corpus 'Какой район и область названы в пункте 1.2 местом государственной регистрации СНТ?' --answer --source pdf` |
| Фиксированная сверка | `docker compose exec -T api python -X utf8 -m scripts.compare_documents $corpus $question --per-source 6` |
| Агентная сверка (LangGraph) | `docker compose exec -T api python -X utf8 -m scripts.compare_documents $corpus $question --agent --trace-tools` |
| Проверка поиска через MCP | `docker compose exec -T api python -X utf8 -m scripts.mcp_client $corpus 'ремонт дорог' --mode bm25 --source transcript --top-k 3 --verify` |

- **Поиск**. `--mode` выбирает `bm25`, `dense` (E5), `hybrid` (RRF) или `rerank` (RRF + BGE). `--source pdf` ограничивает поиск уставом, `--source transcript` — расшифровкой. `--top-k` задаёт максимальное число результатов.
- **Ответ**. `--answer` включает генерацию через Ollama. `--context-chunks` задаёт максимум фрагментов для модели (по умолчанию 4), `--ollama-model` выбирает модель (по умолчанию `qwen3:4b`).
- **Сверка**. `--per-source` задаёт максимум фрагментов на источник, `--pdf-query` и `--transcript-query` позволяют задать отдельные запросы для фиксированного режима. `--agent` запускает LangGraph, который вызывает внутренний поисковый инструмент. `--trace-tools` печатает вызовы инструмента в терминал.
- **MCP**. `scripts.serve_mcp` открывает поиск внешним клиентам через `stdio`. Пример запускает сервер проверочным клиентом, а `--verify` сверяет выдачу с прямым вызовом поиска.

### Оценка качества

| Задача | Команда |
|---|---|
| Оценка поиска E5 по Recall@4 и Recall@5 | `docker compose exec -T api python -X utf8 -m scripts.evaluate_bm25 $corpus "$labels/held_out.jsonl" --mode dense` |
| Прогон RAG с проверкой ID цитат | `docker compose exec -T api python -X utf8 -m scripts.evaluate_answers $corpus "$labels/dev_expanded.jsonl" --question-id exp-01` |
| Сравнение фиксированной и агентной сверки | `docker compose exec -T api python -X utf8 -m scripts.evaluate_comparison run $corpus "$labels/comparison.jsonl"` |
| LLM-as-a-Judge по результатам прогона | `docker compose exec -T api python -X utf8 -m scripts.evaluate_judge $results --corpus $corpus` |

Судья проверяет фактическую корректность, поддержку цитатами и обоснованность отказа. Возьми каталог, который вывела команда `evaluate_answers` или `evaluate_comparison run`, и укажи путь к его `results.json` внутри контейнера. В примере замени `run-…` на имя своего прогона.

```powershell
$results = '/app/local_results/evaluation/private/rag_dev/run-…/results.json'
```

- `--question-id` выбирает пример из разметки. Укажи флаг несколько раз для прогона нескольких вопросов.
- `--device` выбирает устройство для моделей поиска. В текущем Compose E5 работает на CPU в обоих режимах запуска.
- `--corpus` у судьи указывает корпус, из которого он получает тексты эталонных свидетельств. `--ollama-model` выбирает модель судьи, `--manual-review` добавляет сравнение с ручной оценкой в формате судьи.

Команда `evaluate_comparison run` автоматически измеряет полноту поиска, полноту цитирования и задержку. Для подсчёта корректных выводов заполни `manual_review.json` и вызови `evaluate_comparison summarize` с каталогом прогона. [Оценка сверки](docs/evaluation.md#сверка-устава-и-собрания) · [Формат ручной оценки для LLM-судьи](docs/evaluation.md#llm-as-a-judge).

### Трассировка Langfuse

`--trace-langfuse` отправляет трассу отдельного запуска агентной сверки или судьи в Langfuse. Задай `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` и `LANGFUSE_BASE_URL` в окружении и передай их контейнеру через `-e`. Пример ниже использует опубликованный вопрос и корпус СНТ.

```powershell
docker compose exec -T -e LANGFUSE_PUBLIC_KEY -e LANGFUSE_SECRET_KEY -e LANGFUSE_BASE_URL api python -X utf8 -m scripts.compare_documents $corpus $question --agent --trace-langfuse
```

Полный список флагов доступен через `--help`, например `docker compose exec -T api python -m scripts.compare_documents --help`. После работы выполни `docker compose down`. Тома с корпусом, индексом и моделями сохранятся.

## Без Docker на Windows

Создай окружение из корня проекта в PowerShell с Python 3.14 x64.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
hf download intfloat/multilingual-e5-small config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model
python -m dotenv run -- powershell.exe -NoLogo -NoProfile
```

[Шаблон `.env.example`](.env.example) задаёт пути к корпусу и модели.
Скачай E5 до загрузки `.env`, поскольку шаблон включает офлайн-режим.
[Установка PyTorch с CUDA и веса BGE](docs/evaluation.md#воспроизведение-замера-поиска).

Установи Ollama. Если сервер ещё не работает, открой отдельное окно,
активируй `.venv`, загрузи `.env` той же командой и выполни
`& $env:SNT_OLLAMA_EXE serve`. [Ollama для Windows](https://ollama.com/download/windows).
В оболочке с загруженным `.env` подготовь модели и запусти API.

```powershell
& $env:SNT_OLLAMA_EXE pull $env:SNT_OLLAMA_MODEL
python -X utf8 -m scripts.build_corpus --corpus-dir .\documents --output $env:SNT_CORPUS
python -X utf8 -m scripts.encode_corpus $env:SNT_CORPUS
python -X utf8 -m scripts.serve_api
```

API доступен в том же [Swagger UI](http://127.0.0.1:8000/docs).
Для CLI в новом окне снова активируй `.venv` и загрузи `.env`.

```powershell
python -X utf8 -m scripts.search_bm25 $env:SNT_CORPUS 'ремонт дорог' --mode dense --source transcript --top-k 3
```

Для остальных сценариев запускай те же модули `python -X utf8 -m` с теми же
флагами. Используй `$env:SNT_CORPUS` вместо `$corpus`, `.\evaluation\snt`
вместо `$labels` и локальный путь к `results.json` для судьи.
