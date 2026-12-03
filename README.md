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

На [закрытом корпусе СНТ](#результаты-на-закрытом-корпусе) переход с BM25
на multilingual E5 повысил Recall@4 на **28,13 п. п.**, а медианная
задержка поиска снизилась на **54,9%**. Сравнение проведено на одних и
тех же 32 отвечаемых вопросах.

## Публичное демо v0.1.0

Для воспроизведения проекта из чистого клона в [examples/demo](examples/demo)
добавлены синтетический устав и расшифровка собрания вымышленного СНТ «Маяк».
На них можно пройти путь от импорта документов до запросов к API и оценки
качества. Демо показывает ответы с цитатой, различие между обсуждением и
решением и отказ при нехватке сведений. Метрики демо получены на отдельной
публичной выборке.

### Установка на Windows

Для демо нужны Python 3.14 x64 и локальный [Ollama для Windows](https://ollama.com/download/windows).
Команды ниже используют CPU для поиска E5.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dense.txt -r requirements-api.txt
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Настройки демо хранятся в локальном `.env`, который игнорируется Git.
В `.env.example` лежат настройки публичного демо. Запусти команду ниже
из корня проекта в каждом терминале, где будешь выполнять команды демо.
Она открывает PowerShell с переменными из файла. Флаги CLI имеют приоритет
над значениями из `.env`.

```powershell
.\.venv\Scripts\dotenv.exe run -- powershell.exe -NoLogo -NoProfile
```

Для локального запуска Ollama открой отдельный терминал. Если Ollama уже
запущен, используй работающий локальный сервер.

```powershell
.\.venv\Scripts\dotenv.exe run -- ollama serve
```

В терминале с переменными из `.env` загрузи модель, если её ещё нет, и
проверь список.

```powershell
ollama pull $env:SNT_OLLAMA_MODEL
ollama list
```

### Корпус, индекс и CLI

Один раз скачай фиксированную ревизию E5 из обычного PowerShell
перед переходом в офлайн-режим из `.env`.

```powershell
.\.venv\Scripts\hf.exe download intfloat/multilingual-e5-small config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 --local-dir .\local_results\demo\models\e5
```

Дальше используй PowerShell с переменными из `.env`.

```powershell
& $env:SNT_PYTHON -X utf8 -m scripts.build_corpus --pdf $env:SNT_PDF --transcript $env:SNT_TRANSCRIPT --output $env:SNT_CORPUS
& $env:SNT_PYTHON -X utf8 -m scripts.encode_corpus $env:SNT_CORPUS
& $env:SNT_PYTHON -X utf8 -m scripts.search_bm25 $env:SNT_CORPUS 'заявку на ключ' --mode bm25 --source pdf --top-k 1
& $env:SNT_PYTHON -X utf8 -m scripts.search_bm25 $env:SNT_CORPUS 'До какого числа нужно подать заявку на ключ от мастерской?' --answer --source pdf
```

Демо записывает корпус в `local_results/demo/`. Векторы хранятся в
`local_results/embeddings/e5/` под ключом корпуса и настроек.

### FastAPI

Запусти сервис в отдельном терминале из корня проекта.

```powershell
.\.venv\Scripts\dotenv.exe run -- .\.venv\Scripts\python.exe -X utf8 -m scripts.serve_api
```

Отправь запросы из PowerShell с переменными из `.env`.

```powershell
function Invoke-DemoPost($route, $payload) {
    $body = [Text.Encoding]::UTF8.GetBytes(($payload | ConvertTo-Json -Compress))
    $reply = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:${env:SNT_API_PORT}/$route" -Method Post -ContentType 'application/json; charset=utf-8' -Body $body
    [Text.Encoding]::UTF8.GetString($reply.RawContentStream.ToArray()) | ConvertFrom-Json
}

Invoke-RestMethod -Uri "http://127.0.0.1:${env:SNT_API_PORT}/health"
Invoke-DemoPost 'search' @{ query = 'заявку на ключ'; source = 'pdf'; top_k = 1 }
Invoke-DemoPost 'answer' @{ query = 'До какого числа нужно подать заявку на ключ от мастерской?'; source = 'pdf' }
Invoke-DemoPost 'answer' @{ query = 'Что решили по времени пробного запуска поливочной системы?'; source = 'transcript' }
Invoke-DemoPost 'answer' @{ query = 'Какой номер телефона у дежурного по мастерской?'; source = 'pdf' }
```

`/answer` возвращает `answered` с координатами цитат или
`insufficient_evidence` с причиной отказа. Оба статуса используют HTTP 200.
Ошибка модели возвращается как `model_error` с HTTP 503.

Фактические ответы `qwen3:4b` на три запроса `/answer` выше.

| Запрос | Статус | Ответ | Цитата |
|---|---|---|---|
| Срок заявки на ключ | `answered` | До 20 мая | [Устав](examples/demo/charter.pdf), физическая стр. 1, п. 1.1 |
| Время пробного полива | `answered` | В 10:30 в субботу | [Расшифровка](examples/demo/meeting.txt#L3), строка 3, 00:00:56 |
| Телефон дежурного | `insufficient_evidence` | В свидетельствах отсутствует информация о номере телефона дежурного по мастерской. | — |

### Итоговая проверка демо

Фиксированные настройки запуска — E5 на CPU с батчем 16 и пределом 512
токенов, четыре фрагмента на ответ, локальный `qwen3:4b` с окном 4096
токенов и тайм-аутом 120 секунд. При оценке фильтр источника отключён.
В [отложенной выборке](examples/demo/held_out.jsonl) восемь вопросов,
из них шесть отвечаемых и два без ответа. У одного вопроса два эталонных
свидетельства из разных источников.

```powershell
& $env:SNT_PYTHON -X utf8 -m scripts.evaluate_bm25 $env:SNT_CORPUS $env:SNT_QUESTIONS --mode all
$demoIds = 1..8 | ForEach-Object { '--question-id'; 'demo-{0:D2}' -f $_ }
& $env:SNT_PYTHON -X utf8 -m scripts.evaluate_answers $env:SNT_CORPUS $env:SNT_QUESTIONS @demoIds
```

Прогон на Windows с Python 3.14.2, PyTorch 2.11.0+cpu и Transformers
4.57.6 использовал 19 фрагментов, по 12 из устава и 7 из расшифровки.
Поиск работал на Intel Core i7-9700F. Генерация шла через Ollama 0.40.19
на RTX 2070 Super, ID модели `359d7dd4bcda`.

| Метод поиска | Recall@5 по 6 отвечаемым вопросам |
|---|---:|
| BM25 | 83,33% |
| E5 | 100% |
| RRF, до 20 кандидатов от каждого метода, `k = 60` | 100% |

У E5 Recall@4 составил 100%. Проверка ID цитат прошла в 6 из 6 ответов.
Вручную подтверждены 5 из 6 полных и фактически корректных ответов,
поддержка процитированным текстом всех высказанных утверждений в 6 из 6
ответов и обоснованность обоих отказов. В `demo-05` оба свидетельства
попали в контекст, однако ответ сослался только на дату из расшифровки
и упустил регулярное правило из устава.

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
`local_results/corpus/chunks.jsonl`. `--output` задаёт другой путь записи.
Повторный запуск обновляет файл. Git игнорирует результаты в `local_results/`.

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
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-dense.txt
```

Для CPU используй `torch==2.11.0+cpu` с индексом
`https://download.pytorch.org/whl/cpu` и параметр `--device cpu` при запуске.

Веса и токенизатор можно заранее скачать в локальный кэш Hugging Face.
`--model` также принимает путь к каталогу с весами в формате Safetensors.

```powershell
& .\.venv\Scripts\hf.exe download intfloat/multilingual-e5-small config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model
.\.venv\Scripts\python.exe -X utf8 -m scripts.encode_corpus .\local_results\corpus\chunks.jsonl --device cuda --batch-size 16 --max-tokens 512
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
.\.venv\Scripts\python.exe -X utf8 -m scripts.search_bm25 .\local_results\corpus\chunks.jsonl "пример запроса" --mode dense --source pdf --device cuda --batch-size 16 --max-tokens 512
.\.venv\Scripts\python.exe -X utf8 -m scripts.evaluate_bm25 .\local_results\corpus\chunks.jsonl .\local_results\evaluation\private\dev.jsonl --mode both --device cuda --batch-size 16 --max-tokens 512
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
.\.venv\Scripts\python.exe -X utf8 -m scripts.search_bm25 .\local_results\corpus\chunks.jsonl "пример запроса" --mode hybrid --source pdf --top-k 5 --device cuda --batch-size 16 --max-tokens 512
.\.venv\Scripts\python.exe -X utf8 -m scripts.evaluate_bm25 .\local_results\corpus\chunks.jsonl .\local_results\evaluation\private\dev.jsonl --mode all --device cuda --batch-size 16 --max-tokens 512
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
.\.venv\Scripts\python.exe -X utf8 -m scripts.search_bm25 .\local_results\corpus\chunks.jsonl "пример запроса" --mode rerank --device cuda --rerank-top-n 20 --rerank-batch-size 4
.\.venv\Scripts\python.exe -X utf8 -m scripts.evaluate_bm25 .\local_results\corpus\chunks.jsonl .\local_results\evaluation\private\dev.jsonl --mode rerank --device cuda --rerank-top-n 20 --rerank-batch-size 4
```

## Результаты на закрытом корпусе

Корпус из реального устава СНТ и расшифровки собрания содержит 987
фрагментов. Четыре метода сравнивались на одной отладочной выборке из
32 отвечаемых вопросов, по 16 на источник. Два вопроса без ответа
сохранены для оценки отказов. Recall@4 показывает долю эталонных
свидетельств, которая в среднем по вопросам попадает в контекст RAG
из четырёх фрагментов.

| Метод | Recall@4 | Recall@5 | Медиана поиска топ-5 |
|---|---:|---:|---:|
| BM25 | 62,50% | 65,63% | 23,05 мс |
| E5 | 90,63% | 90,63% | 10,40 мс |
| RRF | 78,13% | 81,25% | 33,55 мс |
| RRF + BGE | 92,19% | 93,75% | 146,37 мс |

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
на 1,56 п. п., а медианная задержка поиска примерно в 14 раз выше.

После фиксации настроек E5 дал Recall@5 **100%** на отдельной итоговой
выборке из четырёх отвечаемых вопросов. В этой выборке также был один
вопрос без ответа, который учитывается отдельно от Recall.

### Воспроизведение на локальной разметке

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.compare_retrieval .\local_results\corpus\chunks.jsonl .\local_results\evaluation\private\dev_expanded.jsonl --device cuda --batch-size 16 --max-tokens 512 --rerank-device cuda --rerank-top-n 20 --rerank-batch-size 4 --rounds 3
```

Команда сохраняет настройки до первого запроса. Подробная выдача
хранится локально в `local_results/evaluation/private/comparison_results.json`.
Для этого сравнения использовалась отладочная выборка.

## Ответы по документам через Ollama

Установи зависимости из раздела публичного демо, чтобы получить загрузчик
`.env`. В отдельном терминале запусти локальный сервер Ollama.

```powershell
.\.venv\Scripts\dotenv.exe run -- ollama serve
```

В терминале для запросов загрузи модель, если её ещё нет.

```powershell
ollama pull qwen3:4b
ollama list
.\.venv\Scripts\python.exe -X utf8 -m scripts.search_bm25 .\local_results\corpus\chunks.jsonl "пример вопроса" --answer --device cuda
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
.\.venv\Scripts\python.exe -X utf8 -m scripts.evaluate_answers .\local_results\corpus\chunks.jsonl .\local_results\evaluation\private\dev.jsonl --question-id dev-01 --question-id dev-06 --question-id dev-12 --device cuda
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
