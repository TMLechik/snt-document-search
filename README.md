# snt-document-search

Команды запуска находятся в `scripts/`. В `snt_search/` хранится общий формат
фрагментов (`chunks.py`), код извлечения и разбиения (`ingestion/`) и код поиска
(`search/`). Все команды ниже запускаются в PowerShell из корня репозитория
с Python 3.10 или новее.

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
python -m scripts.build_corpus --corpus-dir .\documents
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
`local_results/corpus/chunks.jsonl`. Обе команды обновляют соответствующий
файл при повторном запуске. Git игнорирует эти файлы корпуса.

## Поиск BM25

Подготовь общий корпус командой из предыдущего раздела, затем запусти поиск из
корня проекта.

```powershell
python -X utf8 -m scripts.search_bm25 .\local_results\corpus\chunks.jsonl "пример запроса" --top-k 5
python -X utf8 -m scripts.search_bm25 .\local_results\corpus\chunks.jsonl "пример запроса" --top-k 5 --source transcript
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
python -X utf8 -m scripts.evaluate_bm25 .\local_results\corpus\chunks.jsonl .\local_results\evaluation\private\dev.jsonl
```

Для итоговой проверки после фиксации настроек запусти ту же команду с
`held_out.jsonl`.

```powershell
python -X utf8 -m scripts.evaluate_bm25 .\local_results\corpus\chunks.jsonl .\local_results\evaluation\private\held_out.jsonl
```

В UTF-8 JSONL разметки каждая запись содержит уникальный `question_id`,
`question`, эталонный `answer` и массив свидетельств `evidence`. У вопроса без
ответа указываются `answer: null` и пустой массив `evidence`.

`source_id` соответствует исходному документу. Для PDF указываются физическая
страница `page_number` от 1 и пункт `clause` при наличии. Для расшифровки
указываются включительный диапазон `line_start`, `line_end` от 1 или
`segment_id`. Если заданы и диапазон, и сегмент, должны совпасть оба.
Необязательный `anchor` различает свидетельства с одинаковыми координатами.
Якорь ищется в тексте фрагмента с нормализацией регистра и пробелов.

Локатор покрыт, если хотя бы один из первых пяти фрагментов совпал по источнику,
странице и указанному пункту либо содержит весь диапазон строк и совпал по
указанному сегменту. Если задан якорь, он также должен присутствовать в этом
фрагменте. Каждый локатор учитывается один раз. Recall@5 усредняет доли
покрытых локаторов по отвечаемым вопросам. Вопросы без ответа подсчитываются
отдельно.

Разметка хранится в `local_results/evaluation/private/`. Git игнорирует
`local_results/`.

## Локальный энкодер E5

Для RTX 2070 Super можно установить PyTorch с CUDA 12.8 в окружение проекта.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r requirements-dense.txt
```

Для CPU используй `torch==2.11.0+cpu` с индексом
`https://download.pytorch.org/whl/cpu` и параметр `--device cpu` при запуске.

Веса и токенизатор можно заранее скачать в локальный кэш Hugging Face.
`--model` также принимает путь к каталогу с весами в формате Safetensors.

```powershell
& .\.venv\Scripts\hf.exe download intfloat/multilingual-e5-small config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model
& $python -X utf8 -m scripts.encode_corpus .\local_results\corpus\chunks.jsonl --device cuda --batch-size 16 --max-tokens 512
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
$python = '.\.venv\Scripts\python.exe'
& $python -X utf8 -m scripts.search_bm25 .\local_results\corpus\chunks.jsonl "пример запроса" --mode dense --source pdf --device cuda --batch-size 16 --max-tokens 512
& $python -X utf8 -m scripts.evaluate_bm25 .\local_results\corpus\chunks.jsonl .\local_results\evaluation\private\dev.jsonl --mode both --device cuda --batch-size 16 --max-tokens 512
```

В режиме `both` оба метода оцениваются на одном корпусе и одной разметке по
тем же правилам Recall@5. Для отдельной оценки E5 можно указать
`--mode dense`. При запуске обеих команд без `--mode` используется BM25.

## Гибридный поиск RRF

`--mode hybrid` запрашивает у BM25 и E5 до 20 результатов на метод с одним
и тем же фильтром источника. RRF суммирует по `chunk_id` вклады
`1 / (60 + rank)`, где позиция `rank` начинается с 1. Если ID повторён внутри
одного списка, учитывается только его первая позиция. При равных итоговых
оценках ID сортируются по возрастанию. К объединённой выдаче применяется
`--top-k`. [Статья о RRF](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf)

```powershell
& $python -X utf8 -m scripts.search_bm25 .\local_results\corpus\chunks.jsonl "пример запроса" --mode hybrid --source pdf --top-k 5 --device cuda --batch-size 16 --max-tokens 512
& $python -X utf8 -m scripts.evaluate_bm25 .\local_results\corpus\chunks.jsonl .\local_results\evaluation\private\dev.jsonl --mode all --device cuda --batch-size 16 --max-tokens 512
```

`--mode all` сравнивает BM25, E5 и RRF на одной разметке по Recall@5.
Для отдельной оценки RRF используй `--mode hybrid`.

## Переранжирование BGE

Скачай веса в локальный кэш Hugging Face. Инференс использует файлы
модели из кэша и уже установленные Transformers и PyTorch.

```powershell
& .\.venv\Scripts\hf.exe download BAAI/bge-reranker-v2-m3 config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model --max-workers 1
```

В режиме `rerank` модель оценивает пары «запрос — фрагмент» для первых
`--rerank-top-n` результатов RRF. По умолчанию это 20 фрагментов, батч 4
и устройство из `--device`. Устройство BGE можно указать отдельно через
`--rerank-device`. На CUDA модель работает в FP16, на CPU — в FP32. Пара
ограничена 512 токенами. Выдача сортируется по логитам модели, при равных
оценках сохраняется порядок RRF. [Карточка модели](https://huggingface.co/BAAI/bge-reranker-v2-m3)

```powershell
& $python -X utf8 -m scripts.search_bm25 .\local_results\corpus\chunks.jsonl "пример запроса" --mode rerank --device cuda --rerank-top-n 20 --rerank-batch-size 4
& $python -X utf8 -m scripts.evaluate_bm25 .\local_results\corpus\chunks.jsonl .\local_results\evaluation\private\dev.jsonl --mode rerank --device cuda --rerank-top-n 20 --rerank-batch-size 4
```

## Сравнение четырёх методов

Все методы искали по одним и тем же 987 фрагментам без фильтра источника.
Отладочная выборка содержит 32 отвечаемых вопроса, поровну по уставу и
расшифровке. Ещё два вопроса сохранены для оценки отказов. Recall@4
показывает, какая доля эталонных свидетельств в среднем по вопросам
попадает в контекст RAG из четырёх фрагментов.

В каждой ячейке указаны **Recall@4 / Recall@5 / медианная задержка**.

| Метод | Все 32 вопроса | Устав, 16 вопросов | Расшифровка, 16 вопросов |
|---|---:|---:|---:|
| BM25 | 62,50% / 65,63% / 23,05 мс | 65,63% / 68,75% / 22,98 мс | 59,38% / 62,50% / 23,12 мс |
| E5 | 90,63% / 90,63% / 10,40 мс | 96,88% / 96,88% / 10,40 мс | 84,38% / 84,38% / 10,44 мс |
| RRF | 78,13% / 81,25% / 33,55 мс | 84,38% / 90,63% / 33,45 мс | 71,88% / 71,88% / 33,56 мс |
| RRF + BGE | 92,19% / 93,75% / 146,37 мс | 96,88% / 96,88% / 149,56 мс | 87,50% / 90,63% / 139,29 мс |

E5 и BGE работали на RTX 2070 Super через CUDA. Задержка измерялась
после прогрева от начала поиска до возврата топ‑5, по 96 запросов на
метод. RRF брал до 20 результатов от BM25 и E5 при `k = 60`.
Первые 20 кандидатов объединённой выдачи составляли общий пул для
сравнения RRF и RRF + BGE.

### Выбор поиска для RAG

- **BM25** служит лексической базой. Он использует совпадения токенов, поэтому
  даёт понятную точку сравнения для запросов с точными терминами и номерами пунктов.
- **E5** выбран для первого RAG. Он дал высокое покрытие в первых четырёх
  результатах на обоих источниках и наименьшую медианную задержку в этом
  прогоне. Режим `dense` использует `intfloat/multilingual-e5-small` на CUDA,
  батч 16, лимит 512 токенов и четыре фрагмента контекста.
- **RRF** объединяет позиции лексической и векторной выдачи. На этой
  выборке его Recall@4 был ниже, а задержка выше, чем у E5.
- **RRF + BGE** дал лучший общий Recall@4. После сверки с оригиналом
  прибавка к E5 свелась к одному дополнительному свидетельству в одном
  вопросе, а медиана выросла примерно в 14 раз. Режим доступен для
  повторного сравнения.

### Воспроизведение

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -X utf8 -m scripts.compare_retrieval .\local_results\corpus\chunks.jsonl .\local_results\evaluation\private\dev_expanded.jsonl --device cuda --batch-size 16 --max-tokens 512 --rerank-device cuda --rerank-top-n 20 --rerank-batch-size 4 --rounds 3
```

Команда сохраняет настройки до первого запроса. Подробная выдача
хранится локально в `local_results/evaluation/private/comparison_results.json`.
Для этого сравнения использовалась отладочная выборка.

## Ответы по документам через Ollama

Установи зависимости RAG в окружение проекта. В отдельном терминале
запусти локальный сервер Ollama с отключёнными облачными функциями.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-rag.txt
$env:OLLAMA_NO_CLOUD = '1'
ollama serve
```

В терминале для запросов загрузи модель, если её ещё нет.

```powershell
ollama pull qwen3:4b
ollama list
$python = '.\.venv\Scripts\python.exe'
& $python -X utf8 -m scripts.search_bm25 .\local_results\corpus\chunks.jsonl "пример вопроса" --answer --device cuda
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
& $python -X utf8 -m scripts.evaluate_answers .\local_results\corpus\chunks.jsonl .\local_results\evaluation\private\dev.jsonl --question-id dev-01 --question-id dev-06 --question-id dev-12 --device cuda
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
