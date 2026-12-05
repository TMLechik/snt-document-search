# snt-document-search

`snt-document-search` — сервис для поиска по документам садоводства и
расшифровкам собраний. Он помогает узнать, что прописано в уставе, о чём
говорили на собрании и какие решения приняли. Сервис даёт короткий ответ
со ссылкой на источник или объясняет, каких сведений не хватает.

Проект написан на Python. BM25 ищет по ключевым словам, multilingual E5 —
по смыслу, а Qwen через Ollama формирует ответы локально. Сервисом можно
пользоваться из командной строки или через API на FastAPI.

Команды запуска находятся в `scripts/`. В `snt_search/` хранится общий формат
фрагментов (`chunks.py`), код извлечения и разбиения (`ingestion/`) и код поиска
(`search/`). Все команды ниже запускаются в PowerShell из корня репозитория
с Python 3.10 или новее.

На [реальном корпусе СНТ](#результаты-на-реальном-корпусе-снт) переход с BM25
на multilingual E5 повысил Recall@4 на **28,13 п. п.**, а медианная
задержка поиска снизилась на **54,2%**. Сравнение проведено на одних и
тех же 32 отвечаемых вопросах.

## Реальный корпус и разметка

В репозитории опубликованы [устав СНТ](documents/regulation/Ustav.pdf)
и [полная расшифровка собрания за 2026 год](documents/transcript_of_meetings/2026/audio.txt).
[Раздел воспроизведения](#воспроизведение-оценки) показывает, как собрать
987 фрагментов, подготовить индекс E5 и повторить оценку.
Git сохраняет исходные байты, от которых зависят SHA-256 и привязка
эталонных свидетельств к документам.

| Разметка | Всего / отвечаемых | Назначение |
|---|---:|---|
| [`evaluation/snt/dev_expanded.jsonl`](evaluation/snt/dev_expanded.jsonl) | 34 / 32 | Отладка поиска и RAG, сравнение четырёх методов |
| [`evaluation/snt/held_out.jsonl`](evaluation/snt/held_out.jsonl) | 18 / 14 | Итоговая проверка E5 |

Оценка и генерация ответов по реальному корпусу выполняются локально.

## Запуск через Docker Compose

На Windows запусти Docker Desktop в режиме Linux-контейнеров с движком
WSL 2. Команды выполняются из корня репозитория в PowerShell.
[Настройка Docker Desktop с WSL 2](https://docs.docker.com/desktop/features/wsl/)

### Первый запуск на CPU

```powershell
docker compose config
docker compose up --build
```

Первый запуск скачивает образы, зависимости, веса E5 и `qwen3:4b`.
Сервис подготовки читает оба документа из `documents/`, собирает корпус
и строит CPU-индекс E5. API стартует после готовности Ollama и завершения
подготовки. Документы и разметка смонтированы только для чтения.

Открой [проверку API](http://127.0.0.1:8000/docs) и выполни
[`/health`, запрос поиска и запрос ответа](#проверка-api-в-браузере) по приведённым ниже
JSON-примерам. API опубликован на `127.0.0.1:8000` хоста. Ollama доступен
внутри сети Compose по адресу `http://ollama:11434`.

Если подготовка завершилась ошибкой, статус сервисов и сообщения доступны
в другом терминале.

```powershell
docker compose ps -a
docker compose logs prepare ollama-model ollama api
```

### Запуск с NVIDIA GPU для Ollama

Для GPU на Windows нужны драйвер NVIDIA с поддержкой WSL 2,
обновлённое ядро WSL и включённый движок WSL 2 в Docker Desktop.
Приложение и E5 продолжают работать на CPU.
[Поддержка GPU в Docker Desktop](https://docs.docker.com/desktop/features/gpu/)

```powershell
docker compose -f compose.yaml -f compose.gpu.yaml up --build
```

После запроса к `/answer` посмотри, на каком устройстве Ollama загрузил модель.

```powershell
docker compose -f compose.yaml -f compose.gpu.yaml exec ollama ollama ps
```

### Оценка и остановка

После подготовки корпуса прогони E5 на итоговой разметке.

```powershell
docker compose run --rm --no-deps api python -m scripts.evaluate_bm25 /app/local_results/snt/chunks.jsonl /app/evaluation/snt/held_out.jsonl --mode dense
docker compose down
```

`down` сохраняет именованные тома с корпусом, индексом, кэшем Hugging Face
и моделью Ollama. Следующий `docker compose up --build` использует
скачанные веса и индекс для неизменившегося корпуса.

## Установка и запуск на Windows

Для воспроизведения использовался Python 3.14 x64. В PowerShell из корня
проекта создай и активируй окружение.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

В каждом новом окне PowerShell снова выполни `.\.venv\Scripts\Activate.ps1`
из корня проекта. Затем выбери сборку PyTorch для своей машины.

CPU

```powershell
python -m pip install torch==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

NVIDIA CUDA 12.8

```powershell
python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

После выбора сборки установи общие зависимости, проверь окружение и
создай локальный файл настроек.

```powershell
python -m pip install -r requirements.txt
python -m pip check
python -X utf8 -m unittest discover -s tests -v
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

[Шаблон `.env.example`](.env.example) указывает на реальный устав,
расшифровку и разметку СНТ. Локальный `.env` игнорируется Git.
Для сборки PyTorch с CUDA можно задать `SNT_E5_DEVICE=cuda`. Флаги CLI
имеют приоритет над настройками из файла.

Скачай веса E5 по [команде ниже](#локальный-энкодер-e5) из PowerShell
с активной `.venv` до загрузки `.env`. Затем открой оболочку с настройками
проекта, собери корпус и проверь поиск.

```powershell
python -m dotenv run -- powershell.exe -NoLogo -NoProfile
```

```powershell
python -X utf8 -m scripts.build_corpus --pdf $env:SNT_PDF --transcript $env:SNT_TRANSCRIPT --output $env:SNT_CORPUS
python -X utf8 -m scripts.encode_corpus $env:SNT_CORPUS
python -X utf8 -m scripts.search_bm25 $env:SNT_CORPUS 'ремонт дорог' --mode bm25 --source transcript --top-k 3
```

### FastAPI

Для ответов подготовь [локальный Ollama](#ответы-по-документам-через-ollama).
В отдельном терминале из корня проекта активируй окружение и загрузи `.env`.

```powershell
.\.venv\Scripts\Activate.ps1
python -m dotenv run -- powershell.exe -NoLogo -NoProfile
```

В открывшейся оболочке запусти API.

```powershell
python -X utf8 -m scripts.serve_api
```

#### Проверка API в браузере

Когда запустится Uvicorn, открой [страницу проверки API](http://127.0.0.1:8000/docs)
в браузере. В каждом примере раскрой нужный маршрут, нажми **Try it out**,
вставь JSON, если он указан, и нажми **Execute**.

1. **`GET /health`** возвращает HTTP 200 и `{"status":"ok"}`.
2. **`POST /search`** возвращает фрагменты расшифровки с номерами строк.

   ```json
   {
     "query": "ремонт дорог",
     "source": "transcript",
     "top_k": 3
   }
   ```

3. **`POST /answer`** при запущенном Ollama возвращает `answered`
   и цитату с координатами в расшифровке.

   ```json
   {
     "query": "Какую сумму назвали в отчёте на собрании за выполненный ремонт дорог?",
     "source": "transcript"
   }
   ```

4. Для проверки отказа отправь ещё один **`POST /answer`**. Ожидаемый
   статус ответа — `insufficient_evidence`.

   ```json
   {
     "query": "Какой кадастровый номер у участка, который обсуждали для размещения новой трансформаторной подстанции?"
   }
   ```

`/answer` возвращает `answered` с координатами цитат или
`insufficient_evidence` с причиной отказа. Оба статуса используют HTTP 200.
Ошибка модели возвращается как `model_error` с HTTP 503.

После проверки останови FastAPI через **Ctrl+C** в терминале с Uvicorn.

## Постраничный импорт PDF

```powershell
python -m pip install -r requirements.txt
python -m scripts.import_pdf .\documents\regulation\Ustav.pdf
```

CLI принимает относительный или абсолютный путь к PDF. Результаты сохраняются
в игнорируемом Git каталоге `local_results/pdf/<document_id>/`.

- `pages.jsonl` содержит по одной записи на каждую физическую страницу. Поля
  `document_id`, `page_number` и `text` хранят идентификатор документа, номер
  страницы с 1 и извлечённый текст.
- `pages.txt` содержит тот же текст с заголовками физических страниц.
- `empty_pages.json` содержит список страниц, с которых не извлечён текст.

`document_id` — SHA-256 исходных байтов PDF. При переносе или переименовании
файла идентификатор сохраняется. Импорт читает текстовый слой PDF.

## Разбиение устава на фрагменты

```powershell
python -m scripts.chunk_pdf .\documents\regulation\Ustav.pdf --max-chars 800
```

Команда использует постраничное извлечение. Абзацы выделяются по пустым
строкам и началу нумерованных блоков. Длинный абзац делится по пробелам,
а слово длиннее лимита делится по символам. Лимит по умолчанию составляет
800 символов. Одиночный нижний колонтитул с номером страницы пропускается.

Команда записывает `chunks.jsonl` в `local_results/pdf/<document_id>/`.
Повторный запуск для того же PDF обновляет файл. Каждая строка JSONL
содержит одну запись со следующими полями.

- `chunk_id` однозначно задаёт фрагмент для неизменных входа и настроек.
- `source_id` совпадает с `document_id` постраничного импорта.
- `source_type` задаёт тип источника (`pdf`).
- `text` содержит текст фрагмента с одной страницы.
- `coordinates` содержит координаты в источнике. Для PDF это
  `page_number` с нумерацией от 1 и `clause` с номером пункта или `null`.

Явная составная метка (например, `2.3.`) задаёт пункт для своего абзаца
и следующих абзацев той же страницы. Привязка действует до новой метки,
строки с одиночным номером и точкой или конца страницы. У продолжения
на следующей странице без своей метки `clause` имеет значение `null`.

## Импорт расшифровки и сборка корпуса

```powershell
python -m scripts.build_corpus --transcript .\documents\transcript_of_meetings\2026\audio.txt
python -m scripts.build_corpus --corpus-dir .\documents --output .\local_results\snt\chunks.jsonl
```

`--corpus-dir` принимает корень с `regulation/Ustav.pdf` и
`transcript_of_meetings/2026/audio.txt`. Для произвольных путей можно указать
`--transcript` и `--pdf` одновременно.

Расшифровка читается как UTF-8 с поддержкой BOM. Каждая строка с текстом даёт
один фрагмент типа `transcript`. В `coordinates` поля `line_start` и `line_end`
задают включительный диапазон исходных строк, пронумерованных от 1 до
очистки текста. `timestamp` добавляется, если в начале той же строки есть
явная метка вида `[MM:SS]` или `[HH:MM:SS]` (допускается дробная часть секунд).
Текст фрагмента начинается после метки. `source_id` — SHA-256 исходных байтов.

Результат одной расшифровки записывается в
`local_results/transcript/<source_id>/chunks.jsonl`. Сборка обоих источников
записывает PDF-фрагменты и фрагменты расшифровки по общей схеме в
`local_results/corpus/chunks.jsonl`. `--output` задаёт другой путь записи.
Повторный запуск обновляет файл. Git игнорирует результаты в `local_results/`.

## Поиск BM25

Подготовь общий корпус командой из предыдущего раздела, затем запусти поиск из
корня проекта.

```powershell
python -X utf8 -m scripts.search_bm25 .\local_results\snt\chunks.jsonl "пример запроса" --top-k 5
python -X utf8 -m scripts.search_bm25 .\local_results\snt\chunks.jsonl "пример запроса" --top-k 5 --source transcript
```

`--source` принимает `pdf`, `transcript` или точный `source_id`. BM25 считает
частоты по всему переданному корпусу и применяет фильтр к кандидатам перед
отбором `top_k`. Результаты сортируются по убыванию оценки, при равенстве —
по возрастанию `chunk_id`.

Токенизация приводит буквы к одному регистру, приравнивает `ё` к `е` и
выделяет последовательности букв и цифр. Поиск сопоставляет формы слов буквально.
CLI выводит тип и ID источника, координаты, оценку, ID чанка и текст фрагмента.

В Python фрагменты можно прочитать через `snt_search.chunks.load_chunks(path)`.
Функция `snt_search.search.bm25.search(corpus, query, top_k=5, source=None)`
возвращает записи исходного формата с дополнительным полем `score`.

## Оценка BM25

Для отладочной проверки используй готовый корпус и локальную разметку.

```powershell
python -X utf8 -m scripts.evaluate_bm25 .\local_results\snt\chunks.jsonl .\evaluation\snt\dev_expanded.jsonl
```

Для итоговой проверки используй [зафиксированные настройки E5](#воспроизведение-оценки).

В UTF-8 JSONL разметки каждая запись содержит уникальный `question_id`,
`question`, эталонный `answer` и массив свидетельств `evidence`. У вопроса без
ответа указываются `answer: null` и пустой массив `evidence`.

`source_id` соответствует исходному документу. Для PDF указываются физическая
страница `page_number` от 1 и пункт `clause` при наличии. Для расшифровки
указываются включительный диапазон `line_start`, `line_end` от 1 или
`segment_id`. Если заданы и диапазон, и сегмент, должны совпасть оба.
Необязательный `anchor` различает свидетельства с одинаковыми координатами.
Якорь ищется в тексте фрагмента с нормализацией регистра и пробелов.

Локатор покрыт, если хотя бы один из первых `k` фрагментов совпал по источнику,
странице и указанному пункту либо содержит весь диапазон строк и совпал по
указанному сегменту. Если задан якорь, он также должен присутствовать в этом
фрагменте. Каждый локатор учитывается один раз. Recall@4 и Recall@5 усредняют
доли покрытых локаторов по отвечаемым вопросам. Вопросы без ответа
подсчитываются отдельно.

Разметка реального корпуса находится в [`evaluation/snt/`](evaluation/snt).
Сгенерированные результаты остаются в игнорируемом Git каталоге `local_results/`.

## Локальный энкодер E5

Установи PyTorch и общие зависимости по [инструкции для Windows](#установка-и-запуск-на-windows).

Веса и токенизатор можно заранее скачать в локальный кэш Hugging Face.
`--model` также принимает путь к каталогу с весами в формате Safetensors.

```powershell
hf download intfloat/multilingual-e5-small config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model
python -X utf8 -m scripts.encode_corpus .\local_results\snt\chunks.jsonl --device cuda --batch-size 16 --max-tokens 512
```

Энкодер читает файлы модели локально. Он добавляет префикс `passage: ` к
фрагментам и `query: ` к запросам, усредняет состояния токенов по
`attention_mask` и нормализует векторы по L2. В долю обрезки входят
фрагменты, длина которых с префиксом и специальными токенами превышает
`--max-tokens`. [Карточка модели](https://huggingface.co/intfloat/multilingual-e5-small)

Кэш создаётся в `local_results/embeddings/e5/`. Каждый ключ кэша имеет свой
подкаталог с матрицей `vectors.npy` в `float32` и файлом `metadata.json`.
Метаданные содержат порядок ID строк матрицы, SHA-256 содержимого корпуса,
модель и её ревизию или отпечаток файлов, параметры энкодера и число
обрезанных фрагментов. При изменении корпуса, его порядка или настроек
команда строит кэш с новым ключом. Повторный запуск с тем же ключом
читает готовую матрицу. Git игнорирует все эти файлы.

## Dense-поиск и сравнение с BM25

В существующей команде поиска `--mode dense` включает E5. Команда берёт
векторы корпуса из кэша с теми же настройками и кодирует запрос с префиксом
`query: `. Оценка равна скалярному произведению двух нормализованных векторов.
Фильтр по типу или ID источника применяется до отбора `top_k`.
При равенстве оценок порядок определяется `chunk_id`.

```powershell
python -X utf8 -m scripts.search_bm25 .\local_results\snt\chunks.jsonl "пример запроса" --mode dense --source pdf --device cuda --batch-size 16 --max-tokens 512
python -X utf8 -m scripts.evaluate_bm25 .\local_results\snt\chunks.jsonl .\evaluation\snt\dev_expanded.jsonl --mode both --device cuda --batch-size 16 --max-tokens 512
```

В режиме `both` оба метода оцениваются на одном корпусе и одной разметке по
тем же правилам Recall@4 и Recall@5. Для отдельной оценки E5 можно указать
`--mode dense`. При запуске обеих команд без `--mode` используется BM25.

## Гибридный поиск RRF

`--mode hybrid` запрашивает у BM25 и E5 до 20 результатов на метод с одним
и тем же фильтром источника. RRF суммирует по `chunk_id` вклады
`1 / (60 + rank)`, где позиция `rank` начинается с 1. Если ID повторён внутри
одного списка, учитывается только его первая позиция. При равных итоговых
оценках ID сортируются по возрастанию. К объединённой выдаче применяется
`--top-k`. [Статья о RRF](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf)

```powershell
python -X utf8 -m scripts.search_bm25 .\local_results\snt\chunks.jsonl "пример запроса" --mode hybrid --source pdf --top-k 5 --device cuda --batch-size 16 --max-tokens 512
python -X utf8 -m scripts.evaluate_bm25 .\local_results\snt\chunks.jsonl .\evaluation\snt\dev_expanded.jsonl --mode all --device cuda --batch-size 16 --max-tokens 512
```

`--mode all` сравнивает BM25, E5 и RRF на одной разметке по Recall@4 и Recall@5.
Для отдельной оценки RRF используй `--mode hybrid`.

## Переранжирование BGE

Скачай веса в локальный кэш Hugging Face. Инференс использует файлы
модели из кэша и уже установленные Transformers и PyTorch.

```powershell
hf download BAAI/bge-reranker-v2-m3 config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model --max-workers 1
```

В режиме `rerank` модель оценивает пары «запрос — фрагмент» для первых
`--rerank-top-n` результатов RRF. По умолчанию это 20 фрагментов, батч 4
и устройство из `--device`. Устройство BGE можно указать отдельно через
`--rerank-device`. На CUDA модель работает в FP16, на CPU — в FP32. Пара
ограничена 512 токенами. Выдача сортируется по логитам модели, при равных
оценках сохраняется порядок RRF. [Карточка модели](https://huggingface.co/BAAI/bge-reranker-v2-m3)

```powershell
python -X utf8 -m scripts.search_bm25 .\local_results\snt\chunks.jsonl "пример запроса" --mode rerank --device cuda --rerank-top-n 20 --rerank-batch-size 4
python -X utf8 -m scripts.evaluate_bm25 .\local_results\snt\chunks.jsonl .\evaluation\snt\dev_expanded.jsonl --mode rerank --device cuda --rerank-top-n 20 --rerank-batch-size 4
```

## Результаты на реальном корпусе СНТ

Четыре метода сравнивались на одних и тех же 987 фрагментах. В отладочной
разметке [`evaluation/snt/dev_expanded.jsonl`](evaluation/snt/dev_expanded.jsonl)
32 отвечаемых вопроса, по 16 на источник, и два вопроса без ответа.
Recall@4 показывает долю эталонных
свидетельств, которая в среднем по вопросам попадает в контекст RAG
из четырёх фрагментов.

| Метод | Recall@4 | Recall@5 | Медиана поиска топ-5 |
|---|---:|---:|---:|
| BM25 | 62,50% | 65,63% | 22,44 мс |
| E5 | 90,63% | 90,63% | 10,29 мс |
| RRF | 78,13% | 81,25% | 32,78 мс |
| RRF + BGE | 92,19% | 93,75% | 153,60 мс |

В таблице приведены медианы повторного прогона на заново собранном
корпусе. Recall@4 и Recall@5 совпали с первым прогоном.
Замеры сделаны после прогрева, от вызова функции поиска до возврата
пяти результатов, без фильтра источника. Для каждого метода выполнено
три прохода по 32 вопросам. E5 и BGE работали на RTX 2070
Super через CUDA. E5 использовал кэш векторов корпуса, а текущий BM25
вычислял статистики по корпусу на каждом запросе. RRF брал до 20
результатов от каждого метода при `k = 60`. До 20 первых результатов
RRF составляли пул для BGE.

E5 выбран для RAG за высокое покрытие при минимальной медианной
задержке в этом сравнении. Recall@4 вырос с 65,63% до 96,88% по уставу
и с 59,38% до 84,38% по расшифровке. У RRF + BGE Recall@4 выше E5
на 1,56 п. п., а медианная задержка поиска примерно в 15 раз выше.

На новой итоговой выборке
[`evaluation/snt/held_out.jsonl`](evaluation/snt/held_out.jsonl)
E5 показал **Recall@4 92,86%** и **Recall@5 92,86%**. Обе метрики рассчитаны
по 14 отвечаемым вопросам, по семь на источник. Четыре вопроса без
ответа учтены отдельно. Эталонные локаторы сверены с оригиналами и
зафиксированы до просмотра выдачи. Для прогона сохранены прежние
настройки E5 на CUDA.

### Воспроизведение оценки

Установи зависимости для [E5 с CUDA](#локальный-энкодер-e5) и скачай веса
[E5](#локальный-энкодер-e5) и [BGE](#переранжирование-bge) по командам
из соответствующих разделов. Для повторения замера укажи
`SNT_E5_DEVICE=cuda` в локальном `.env` и открой оболочку из раздела
[установки](#установка-и-запуск-на-windows). Пути, параметры E5 и
офлайн-режим Hugging Face загрузятся из файла.

Для измерений использовались PyTorch
2.11.0+cu128 и Transformers 4.57.6, ревизия E5
`614241f622f53c4eeff9890bdc4f31cfecc418b3`, ревизия BGE
`953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`.

```powershell
python -X utf8 -m scripts.build_corpus --pdf $env:SNT_PDF --transcript $env:SNT_TRANSCRIPT --output $env:SNT_CORPUS
python -X utf8 -m scripts.encode_corpus $env:SNT_CORPUS
python -X utf8 -m scripts.compare_retrieval $env:SNT_CORPUS $env:SNT_QUESTIONS
python -X utf8 -m scripts.evaluate_bm25 $env:SNT_CORPUS $env:SNT_HELD_OUT --mode dense
```

`compare_retrieval` сохраняет настройки до первого запроса. Каждый
повторный прогон обновляет локальный отчёт
`local_results/evaluation/private/comparison_results.json`.

## Ответы по документам через Ollama

Установи [Ollama для Windows](https://ollama.com/download/windows).
В отдельном терминале из корня проекта запусти локальный сервер.
Для переносной установки задай путь к исполняемому файлу в
`SNT_OLLAMA_EXE`, а путь к каталогу моделей в `OLLAMA_MODELS`.

```powershell
.\.venv\Scripts\Activate.ps1
python -m dotenv run -- powershell.exe -NoLogo -NoProfile
```

В открывшейся оболочке запусти Ollama.

```powershell
& $env:SNT_OLLAMA_EXE serve
```

В другом терминале с активной `.venv` и загруженным `.env` загрузи модель,
если её ещё нет, и проверь ответ по расшифровке.

```powershell
& $env:SNT_OLLAMA_EXE pull $env:SNT_OLLAMA_MODEL
& $env:SNT_OLLAMA_EXE list
python -X utf8 -m scripts.search_bm25 $env:SNT_CORPUS 'Какую сумму назвали в отчёте на собрании за выполненный ремонт дорог?' --answer --source transcript
```

Поиск в режиме `--answer` по умолчанию использует E5 и передаёт модели
до четырёх фрагментов. `--mode` позволяет выбрать другой режим поиска,
а `--context-chunks` задаёт число фрагментов для ответа. Настройки Ollama
можно переопределить флагами `--ollama-model` (по умолчанию `qwen3:4b`),
`--ollama-url` (`http://localhost:11434`), `--ollama-timeout` (120 секунд)
и `--ollama-context-tokens` (4096 токенов).

Модель получает вопрос и пронумерованные свидетельства. CLI проверяет
формат ответа и каждый ID цитаты, затем печатает источник и координаты
из метаданных фрагмента. При недостатке сведений CLI показывает причину
отказа. Ошибка вызова или некорректный ответ модели дают код выхода 2.
Пустая выдача обрабатывается без вызова модели. Соединения разрешены
с локальным Ollama, а трассировка LangSmith отключена для генерации.
[Документация ChatOllama](https://reference.langchain.com/python/langchain-ollama/langchain_ollama/chat_models/ChatOllama)

### Проверка ответов на отладочной выборке

```powershell
python -X utf8 -m scripts.evaluate_answers $env:SNT_CORPUS $env:SNT_QUESTIONS --question-id dev-01 --question-id dev-06 --question-id dev-12
```

Каждый запуск создаёт каталог в `local_results/evaluation/private/rag_dev/`.
`results.json` сохраняет настройки, контекст, ответы, покрытие эталонных
локаторов и автоматическую проверку ID цитат. Для ответа с валидными
ID ставится `valid`, для выдуманных ID — `invalid`. У отказа без цитат
проверка имеет значение `not_applicable`. При ошибке вызова или
некорректном JSON без проверяемого списка ID используется `not_checked`.

После сверки с оригиналами в `manual_review.json` отдельно отметь
фактическую корректность, поддержку утверждений процитированным текстом
и обоснованность отказа. Замени `pending` на `pass`, `fail` или
`not_applicable` и укажи причину в `notes`. Валидный ID проверяет
привязку к контексту. Поддержку утверждения оценивай по тексту самой
цитаты. Итоговая выборка хранится отдельно от этого прогона.

## Сверка устава и собрания

В оболочке с активной `.venv` и загруженным `.env` запусти два примера
при работающем Ollama.

```powershell
python -X utf8 -m scripts.compare_documents $env:SNT_CORPUS 'Утверждение нового члена правления от девятой зоны: «Да, утверждаем». В части того, кто утверждает кандидатуру, совпадает ли это с пунктом 9.2 устава?' --per-source 3 --pdf-query 'Избрание членов Правления производится в следующем порядке: Члены Товарищества на собрании каждой садовой зоны определяют из своего состава кандидатуру члена правления, по одному от каждой зоны. Кандидатура вносится в общий список кандидатов в Правление, который утверждается общим собранием членов СНТ.'
python -X utf8 -m scripts.compare_documents $env:SNT_CORPUS 'Предусматривает ли устав перевод питьевых колонок на карточную систему и было ли принято такое решение на собрании?' --per-source 2 --transcript-query 'Рассмотреть вопрос о переводе колонн питьевого водопровода на карточную систему. Говорили, что карточки изготовлены.'
```

```powershell
$corpus = '/app/local_results/snt/chunks.jsonl'

docker compose exec -T api python -X utf8 -m scripts.compare_documents $corpus 'Утверждение нового члена правления от девятой зоны: «Да, утверждаем». В части того, кто утверждает кандидатуру, совпадает ли это с пунктом 9.2 устава?' --per-source 3 --pdf-query 'Избрание членов Правления производится в следующем порядке: Члены Товарищества на собрании каждой садовой зоны определяют из своего состава кандидатуру члена правления, по одному от каждой зоны. Кандидатура вносится в общий список кандидатов в Правление, который утверждается общим собранием членов СНТ.'

docker compose exec -T api python -X utf8 -m scripts.compare_documents $corpus 'Предусматривает ли устав перевод питьевых колонок на карточную систему и было ли принято такое решение на собрании?' --per-source 2 --transcript-query 'Рассмотреть вопрос о переводе колонн питьевого водопровода на карточную систему. Говорили, что карточки изготовлены.'
```

Для одного вопроса выполняется один поиск по уставу и один по расшифровке.
По умолчанию E5 берёт до трёх фрагментов на сторону. Параметр
`--per-source 2` в примерах воспроизводит глубину эталонного прогона.
Каталог оригиналов можно задать через `--corpus-dir`.
Оба поиска по умолчанию используют исходный вопрос. Флаги `--pdf-query`
и `--transcript-query` уточняют формулировку для конкретного источника.
Найденные реплики передаются модели в порядке оригинала. Перед сверкой
модель отдельно проверяет, есть ли в найденных фрагментах устава
прямое положение по теме вопроса.

Результат в JSON содержит объяснение и отдельные списки `pdf` и
`transcript`. Текст цитат, координаты и ссылки на оригиналы привязаны к
найденным фрагментам. Связь с оригиналом проверяется по SHA-256 документа.
`transcript_kind` обозначает явно принятое решение (`decision`),
обсуждение (`discussion`) или сообщение (`statement`).

Для `matches` и `differs` нужны цитаты с обеих сторон. При
`insufficient_evidence` сохраняются найденные свидетельства и
объясняется, чего не хватает. Ошибка модели или недопустимый ID дают
`model_error` и код выхода 2.

Отдельная [разметка сверки](evaluation/snt/comparison.jsonl) содержит
ожидаемые выводы, тип реплики, параметры поиска и эталонные координаты
для этих двух случаев.

### Сверка с агентом

При работающем Ollama добавь `--agent`, чтобы Qwen сама формулировала
запросы к уставу и расшифровке.

```powershell
python -X utf8 -m scripts.compare_documents $env:SNT_CORPUS 'Совпадает ли с пунктом 9.2 устава то, как на собрании утвердили нового члена правления от девятой зоны?' --agent --trace-tools
```

Агент может запросить до трёх фрагментов за вызов. Лимит составляет четыре
вызова за вопрос, включая вызовы с неверными аргументами и несколько
вызовов из одного сообщения. При достижении лимита модель формирует вывод
по уже полученным фрагментам. Результат имеет тот же JSON-формат, что и
фиксированная сверка. Флаг `--trace-tools` выводит в stderr аргументы,
статусы вызовов и ID найденных фрагментов.
