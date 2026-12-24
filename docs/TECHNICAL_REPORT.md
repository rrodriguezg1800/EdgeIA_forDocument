# EdgeDoc Review — Technical Report

Implementation report for the master's thesis *"Modelo de procesamiento en el borde (Edge AI) para la
revisión automatizada de documentos confidenciales en computadoras portátiles sin dependencia de red"*.

Version 1.0.0 · state of the repository on 2026-11-10 · all measurements were taken on one laptop:
Intel Core i5-9500 (6 cores, no hyper-threading), 16 GB RAM, Intel UHD 630 (not used), Windows 11,
Python 3.13, llama-cpp-python 0.3.36 (CPU build).

## 1. Purpose and constraints

EdgeDoc Review answers natural-language questions about a user's PDF, Word and Excel files with a quantized
Small Language Model (SLM) that runs on the laptop's CPU. Three constraints shape every decision:

| Constraint | Consequence in the design |
|---|---|
| **Air-gapped.** No network exposure, telemetry or external API. | Inference, embeddings, storage and interface all run in one local process that opens no socket. One script (`scripts/provision.py`) downloads the models beforehand; nothing else can reach the network. |
| **Laptop hardware.** CPU-only, 16 GB RAM. | 4-bit GGUF model (2.4 GB) and a 107 M-parameter embedder, both through llama.cpp; exhaustive vector search inside SQLite; a CPU budget that always leaves one core free. |
| **Open source.** No paid licence, no vendor lock-in. | Every dependency and both default models carry OSI-approved licences (section 11). |

## 2. Architecture

```
PROVISIONING (once, online)      scripts/provision.py -> models + SHA-256 manifest
======================== from here on, no network ========================
INGESTION
  PDF / DOCX --> parser (text, headings, tables) --> chunks of 600 tokens, 100 of overlap --+
  XLSX / CSV --> table detection, merged cells, formulas, units                             |
                   |--> typed SQL tables (xl_*)                                             +--> embedder --> SQLite
                   +--> schema cards + row cards (text) ------------------------------------+
  entity linker: Excel key values + codes found in every chunk --> entity_links
QUERY
  question --> router --+--> hybrid retrieval (vectors + BM25, RRF), 5 chunks --> entity hop across files --+
                        +--> text-to-SQL (grammar-constrained SELECT, read-only sandbox) -------------------+
                                                   context builder with source tags [S1]..[Sn] <-----------+
                                                   --> SLM (llama.cpp, GGUF 4-bit) --> bulleted answer
                                                   --> tags replaced by [document / sheet or page]
METRICS   per-stage latency, time to first token, tokens/s, peak memory --> SQLite, results/ and status bar
```

Everything runs in one Python process. The desktop window lives on the main thread; one background thread
owns the pipeline and executes every operation in sequence. The two models are loaded once and shared.

## 3. Repository structure

```
config.toml                 all settings, commented in Spanish
run_app.py                  launcher: installs the network guard, then starts the desktop application
EdgeDoc Review.bat          the same launcher without a console window
app.py                      desktop interface (PySide6): Engine worker, chat widgets, main window
requirements.txt            runtime dependencies, pinned
requirements-dev.txt        test and corpus-generation dependencies
edgedoc/
  __init__.py, __main__.py  package version; `python -m edgedoc`
  config.py                 typed configuration, data-folder location, consistency checks
  runtime.py                CPU budget and the load-once model registry
  netguard.py               in-process network guard and open-socket report
  metrics.py                per-stage timer with a background memory sampler
  store.py                  SQLite schema, vector and BM25 search, Excel tables, SQL sandbox, entities
  embeddings.py             GGUF embedder, load-time verification, hashing baseline
  llm.py                    GGUF language model: flash attention, quantized KV cache, streaming, grammars
  retrieval.py              dense + BM25 fusion (RRF), per-table cap, entity expansion
  router.py                 text / table / hybrid routing
  sqlgen.py                 text-to-SQL over the Excel tables
  rag.py                    orchestration: prompt, context budget, citations, abstention, metrics
  cli.py                    doctor, ingest, ask, list, reindex, remove, reset
  ingest/
    documents.py            PDF, Word, Markdown and text parsers
    excel.py                workbook parser: tables, headers, totals, units, formulas, text cards
    chunking.py             heading-aware chunker sized in tokens
    entities.py             entity gazetteer and cross-format links
    pipeline.py             parse -> chunk -> embed -> store, with change detection
evaluation/
  sample_corpus.py          synthetic contract, policy and workbook
  gold_sample.jsonl         16 questions on the sample corpus
  gold_test_documents.jsonl 10 questions on Test_Documents/mock
  run_eval.py               retrieval, answer, latency and memory metrics
  benchmark.py              several models or quantization levels, one process each
scripts/
  provision.py              one-time model download with pinned checksums (stdlib only)
  make_test_documents.py    generates the three mock test files
  firewall_block.ps1        Windows Firewall rule that blocks the interpreter's outbound traffic
Test_Documents/mock/        generated mock PDF, Word and Excel files (other files in Test_Documents are git-ignored)
tests/                      102 tests; no model files and no display needed
docs/TECHNICAL_REPORT.md    this file
```

Runtime data never lives in the repository. Models, the index and evaluation results are kept in a data
folder, `~/EdgeDocReview` by default (`paths.home` or `EDGEDOC_HOME`), which must stay outside cloud-synced
folders; `python -m edgedoc doctor` checks that.

## 4. Components

### 4.1 Configuration (`edgedoc/config.py`, `config.toml`)

Typed dataclasses with defaults; `config.toml` overrides them. An unknown key or a value of the wrong type
stops the program with a message instead of being ignored. `Config.problems()` reports settings that
contradict each other (for example a context window too small for five full chunks plus the answer).

| Section | Key | Default | Meaning |
|---|---|---|---|
| `llm` | `model` | `microsoft_Phi-4-mini-instruct-Q4_K_M.gguf` | GGUF file in `<home>/models` |
| | `n_ctx` | `6144` | context window in tokens |
| | `n_threads` | `0` | `0` = physical cores − 1; larger values are capped to that |
| | `n_batch` | `256` | prompt batch size |
| | `max_tokens` | `640` | answer length limit |
| | `temperature` | `0.1` | |
| | `flash_attn` | `true` | flash attention |
| | `kv_cache_type` | `"q8_0"` | `f16`, `q8_0` or `q4_0` |
| `embeddings` | `model` | `granite-embedding-107m-multilingual-Q8_0.gguf` | 384 dimensions, 512-token window |
| | `backend` | `"llama_cpp"` | `"hashing"` is a model-free baseline for tests |
| `ingest` | `chunk_tokens` / `overlap_tokens` | `600` / `100` | text chunk size and overlap |
| | `max_row_cards` | `400` | Excel rows per table that get their own embedded card |
| | `pdf_backend` | `"pdfplumber"` | `"docling"` is optional and untested |
| `retrieval` | `mode` | `"hybrid+entity"` | `dense`, `bm25`, `hybrid`, `hybrid+entity` |
| | `k_dense` / `k_bm25` | `20` / `20` | candidates per ranking before fusion |
| | `k_final` | `5` | chunks in the prompt; five is the floor |
| | `k_expand` | `2` | extra chunks brought in through entity links |
| `sql` | `enabled`, `max_tables`, `max_rows`, `retries` | `true`, `3`, `40`, `1` | text-to-SQL path |
| `security` | `netguard` | `true` | in-process network guard |

### 4.2 CPU budget and model registry (`edgedoc/runtime.py`)

- `inference_threads(requested)` returns `max(1, physical_cores − 1)`. A configured value can only lower it.
  Both the SLM and the embedder take their thread count from this function, for prompt evaluation and for
  generation (`n_threads` and `n_threads_batch`).
- `shared(key, factory)` is a process-wide registry. The first call for a key runs the factory under a lock;
  every later call returns the same object. `build_llm` and `build_embedder` go through it, keyed by model
  path and load parameters, so any number of `RagPipeline` objects share one copy of each model. A failed
  load is not cached. `load_counts` records real loads; the desktop run in section 6.4 shows one per model.

### 4.3 Language model (`edgedoc/llm.py`)

`LlamaCppLLM` wraps `llama_cpp.Llama`, in-process, with memory-mapped weights.

- **Weights quantization.** The default file is Phi-4-mini-instruct in Q4_K_M (4-bit, 2.4 GB). Q5_K_M and
  Q8_0 files of the same and of other models can be provisioned and compared with `evaluation/benchmark.py`.
- **KV-cache quantization.** `type_k` and `type_v` are set to `GGML_TYPE_Q8_0` (or `Q4_0`), which stores the
  attention cache in 8 (or 4) bits instead of 16.
- **Flash attention** is enabled; llama.cpp requires it for a quantized KV cache.
- **Fallback.** If the build rejects a combination, the loader retries with `f16` + flash attention, then
  with neither, and records what it ended up with (`runtime_info()`, shown in the window and saved with every
  evaluation run).
- **Constrained output.** `complete()` accepts a GBNF grammar (SQL generation) or a JSON schema (routing).
- **Streaming.** `stream()` yields text pieces and leaves timing in `last`: time to first token, tokens per
  second, prompt and completion token counts. Closing the generator stops the inference and still records
  the partial result, which is how the Stop button works. `<think>` blocks of reasoning models are filtered.

### 4.4 Embeddings and their verification (`edgedoc/embeddings.py`)

- **Model.** `granite-embedding-107m-multilingual` (Q8_0, 384 dimensions, Apache-2.0), run through llama.cpp
  with the same thread budget. Vectors are L2-normalized.
- **Load-time verification.** A GGUF embedding file converted with the wrong tokenizer loads without error
  and returns vectors that are nearly identical for every text. This happened during development with a
  public `multilingual-e5-small` conversion (cosine similarities of 0.91 to 0.95 between unrelated texts).
  `sanity_check` therefore embeds one Spanish and one English probe at load time (a question, a related
  passage, an unrelated passage) and refuses the model when the related passage does not win by a margin of
  at least 0.05. The index also stores the embedder's name and dimension and refuses to mix two models.
- **Passages longer than the model's window.** A 600-token chunk exceeds the 512-token window. Such a
  passage is split into overlapping parts, each repeating the header line (file name and section path); the
  part vectors are averaged and re-normalized. Measured on a 2,520-token passage, a question about its end
  scored 0.78 against the pooled vector and 0.70 against a first-window-only vector.
- **Hashing baseline.** `HashingEmbedder` (signed feature hashing over words and character trigrams) needs
  no model. The test suite uses it, so tests run anywhere.

### 4.5 Ingestion (`edgedoc/ingest/`)

- **Documents** (`documents.py`). PDF through pdfplumber (text, tables removed from the running text and
  kept as Markdown tables, repeated headers and footers dropped, page numbers kept for citations); Word
  through python-docx (heading styles, tables in reading order); Markdown and plain text. Headings in PDFs
  are inferred from numbering, keywords and capitalization. Pages without a text layer are reported; OCR runs
  only if Tesseract and `pytesseract` are installed.
- **Workbooks** (`excel.py`). Each sheet is scanned for table regions. The parser resolves merged cells and
  two-level headers, separates total rows and notes, infers column types and units from number formats, and
  computes formulas that have no cached value with a whitelisted evaluator. Every table is stored twice:
  as a typed SQL table (`xl_d<doc>_<sheet>_<n>`) for exact computation, and as text (a schema card plus one
  card per row) for semantic retrieval.
- **Chunking** (`chunking.py`). Paragraphs are packed per section up to `chunk_tokens`, measured with the
  embedding model's tokenizer. A chunk closes when the next paragraph would not fit. The next chunk starts
  with the last whole sentences of the previous one, up to `overlap_tokens` and never more than half of it.
  The overlap does not cross a heading. Paragraphs and sentences longer than the limit are split, and a long
  table is cut between rows with its header repeated. Every chunk carries its heading path (context) and a
  locator (page, section or cell range).
- **Entities** (`entities.py`). A gazetteer built from Excel text columns, plus codes, e-mails and long
  numbers found by pattern, is matched in every chunk (exact, and fuzzy at RapidFuzz ratio ≥ 90 for terms of
  eight characters or more). Entities that occur in at least two chunks become links between formats.
- **Pipeline** (`pipeline.py`). Files are indexed where they are; nothing is copied. A document's fingerprint
  is its SHA-256 plus, for text documents, the chunking settings. An unchanged file is skipped; a file whose
  content or chunking settings changed replaces its old version. `python -m edgedoc reindex` and a button in
  the window re-ingest documents left stale by a settings change.

### 4.6 Storage (`edgedoc/store.py`)

One SQLite file: `documents`, `chunks` (text, context, locator, float32 embedding BLOB), `chunks_fts`
(FTS5, `unicode61 remove_diacritics 2`), `entities`, `entity_links`, `xl_tables` (catalogue) plus the
`xl_*` data tables, `metrics`, `meta`. Vector search is exhaustive cosine distance through `sqlite-vec`,
with a NumPy fallback when the extension cannot be loaded.

`run_readonly_sql` is the sandbox for generated SQL: a single `SELECT`, executed on a separate read-only
connection (`?mode=ro`), with an authorizer that allows nothing but reads of the registered `xl_*` tables,
a step budget, and SQLite's double-quoted-string fallback disabled so that a hallucinated column name is an
error instead of a silent string literal.

### 4.7 Retrieval (`edgedoc/retrieval.py`)

Dense and BM25 rankings (at least `k` candidates each, 20 by default) are fused by Reciprocal Rank Fusion
(k = 60). Before the fusion each ranking is thinned to at most three row cards per table: the rows of one
table share headers and wording, so they can fill a dense ranking and outvote a chunk that only one ranking
found (section 8, finding 3). After the fusion, row cards of one table are capped at `max(2, k // 2)` so
that near-duplicate rows cannot push the text passages out. In `hybrid+entity` mode, up to `k_expand` further chunks are added by following entity
links: entities named in the question weigh double, entities shared by at least two of the top three hits
are followed only into other documents, and documents not yet covered come first. This hop is what brings
the Excel row next to the contract clause that mentions the same contract number.

### 4.8 Routing (`edgedoc/router.py`)

Keyword rules decide between `text`, `table` and `hybrid` (aggregation words, document words, column
headers named in the question). Only when the rules are not confident does the SLM classify the question,
with output constrained to a JSON schema.

### 4.9 Text-to-SQL (`edgedoc/sqlgen.py`)

For `table` and `hybrid` routes the SLM writes one `SELECT` under a GBNF grammar. The prompt lists the
candidate tables with column names, types, ranges, sample values and any stored value the question
mentions. The statement runs in the sandbox of section 4.6; on failure the error and the list of valid
names go back to the model for one retry. A query that returns a verdict instead of data
(`CASE … THEN 'Sí'`) is refused: it would reach the answer prompt labelled as an exact result although it
was computed without the text documents (section 8, finding 2). When no query succeeds, the answer falls
back to retrieved passages alone.

### 4.10 Orchestration and answer generation (`edgedoc/rag.py`)

- **Prompt.** The system prompt casts the model as an expert data analyst and requires complete, detailed
  and structured answers, bullet points, an explicit comparison when several sources are present, and a
  citation at the end of every claim. It also keeps the grounding rules: use only the context, do not
  compute, and answer with a fixed sentence when the context lacks the answer. A format template and a
  one-line reminder after the question were added because the 4-bit model did not follow the bare
  instructions consistently.
- **Retrieval depth.** `Config.context_chunks` is `max(5, k_final)` on every route; the earlier shortcut that
  halved the context when a SQL result was available was removed. With entity expansion a prompt usually
  carries seven chunks.
- **Context budget.** Sources are added in rank order while they fit in
  `n_ctx − max_tokens − prompt overhead`. A source that does not fit is cut at a word boundary and flagged
  instead of dropped. `Config.required_n_ctx` (4,540 tokens with the defaults) guarantees five full chunks.
- **Citations.** The model cites short tags (`[S1]`). `expand_citations` replaces each tag with the exact
  `[document / sheet, page or section]` reference, so a reference cannot be misquoted. The command line
  does it on the stream (`CitationStream`); the window renders each reference as a link to the source list.
- **Abstention.** A refusal is recognized in the fixed wording or in the model's own words when it opens
  the answer. A one-line refusal is replaced by the fixed sentence; a refusal sentence echoed after a real
  answer is removed.
- **Metrics.** Every stage (route, sql, retrieve, context, generate) is timed and its peak memory recorded;
  the result is returned with the answer and stored in the `metrics` table.

### 4.11 Desktop application (`app.py`, `run_app.py`)

PySide6 (Qt Widgets). No web server, no browser, no port.

- **`Engine`** is a `QObject` moved to a `QThread`. It creates the pipeline, loads both models at start-up
  and runs ingestion, removal, reset and questions one at a time. The window talks to it only through
  queued signals. A `threading.Event` carries the Stop request into a running inference.
- **Sidebar.** Add files or a folder (or drag and drop), list and remove indexed documents, empty the
  index, re-index stale documents, choose the retrieval mode, switch SQL on or off, start a new conversation,
  and see the loaded engine (models, threads, context size, KV-cache type).
- **Chat.** Bubbles are auto-sized rich-text views. Tokens are rendered as Markdown as they arrive. Each
  answer shows its route, total time, time to first token, tokens per second and peak memory, with a
  collapsible list of sources (reference, how it was retrieved, the passage, and the SQL that ran).
- **Status bar.** State; inference latency (a live counter, then the last answer's total, time to first
  token and tokens/s); resident memory of the process and system RAM use; CPU share; open sockets and
  blocked network attempts.
- **Theme.** Follows the system's light or dark setting with explicit colours for every surface.

### 4.12 Network isolation (`edgedoc/netguard.py`)

| Layer | Mechanism |
|---|---|
| Code paths | Inference and storage are in-process; the interface opens no socket; only `scripts/provision.py` downloads, and it never imports the application. |
| In-process guard | Installed before Qt and the models load. `connect`, `connect_ex`, `bind`, `sendto`, name resolution and asyncio's Windows proactor connect raise `AirGapViolation` unless the target is loopback. Attempts are logged and shown in the status bar. |
| Offline switches | `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `DO_NOT_TRACK` forced on. The application imports only QtCore, QtGui and QtWidgets. |
| Operating system | The guard cannot stop native code that opens its own socket. The authoritative layer is a disabled adapter or `scripts/firewall_block.ps1`, which blocks outbound traffic for `python.exe` and `pythonw.exe`. |
| Provenance | Every model is pinned to a SHA-256 in `provision.py` and re-verified by `doctor`. |

`netguard.open_sockets()` lists the process's network endpoints; the desktop run in section 6.4 reported
none and no blocked attempt. This is a socket-level check, not a packet capture.

### 4.13 Command line (`edgedoc/cli.py`)

`doctor` (installation, checksums, guard self-test, CPU budget, configuration problems), `ingest`, `ask`,
`list`, `reindex`, `remove`, `reset --yes`. Configuration errors print one `ERROR:` line and exit with 2.

## 5. Optimizations and what they measured

All figures: Phi-4-mini Q4_K_M, one 1,644-token prompt followed by generation, one fresh process per row.

| Threads | Flash attn. | KV cache | `n_ctx` | Resident memory | Prompt reading | Generation |
|---|---|---|---|---|---|---|
| 6 (all cores) | off | f16 | 4096 | 4,304 MB | 48.1 tok/s | 7.8 tok/s |
| 5 | off | f16 | 4096 | 4,305 MB | 48.3 tok/s | 7.7 tok/s |
| 5 | on | f16 | 4096 | 4,270 MB | 53.8 tok/s | 6.3 tok/s |
| 5 | on | q8_0 | 4096 | 4,037 MB | 32.7 tok/s | 6.7 tok/s |
| 5 | on | f16 | 6144 | 4,515 MB | 53.4 tok/s | 7.1 tok/s |
| **5** | **on** | **q8_0** | **6144** | **4,175 MB** | **35.7 tok/s** | **7.6 tok/s** |
| 5 | on | q8_0 | 8192 | 4,311 MB | 33.8 tok/s | 7.3 tok/s |
| 5 | on | q4_0 | 8192 | 4,056 MB | 28.2 tok/s | 6.0 tok/s |

The row in bold is the shipped default. What the table shows:

- **Thread cap.** Five threads are as fast as six on this CPU, so leaving one core free costs nothing.
- **KV-cache quantization.** `q8_0` saves about 340 MB at a 6,144-token context (8 % of the process) and
  slows prompt reading by about a third. `q4_0` saves about 250 MB more at 8,192 tokens and is slower again.
  On a CPU this is a memory-for-latency trade, not a free gain. `kv_cache_type = "f16"` reverses it.
- **Flash attention** alone changes little on CPU.
- **Batch size** (64, 128, 256, 512) changed neither memory nor speed by more than a few percent.
- **Net effect against the previous defaults** (6 threads, f16, 4,096 tokens): 129 MB less memory (3 %),
  26 % slower prompt reading. Most of the process's memory is the memory-mapped model file, which these
  settings do not touch.

The interface change removed 27 packages (Streamlit and what only it needed, including an HTTP client and
two web servers) and 220 MB from the virtual environment. Inside the process the two toolkits differ little
at import time (+32 MB for Streamlit, +21 MB for PySide6); the saving on the user's side is the browser tab,
which was not measured.

## 6. Evaluation

### 6.1 Method

`evaluation/run_eval.py` ingests a corpus into a separate index, asks every gold question and scores:
retrieval (hit rate, recall of gold passages, MRR, nDCG, recall@10), answers (required strings and numbers,
excluded phrases, abstention on unanswerable questions), citation precision, numeric groundedness, per-stage
latency and peak memory. The string checks are lenient by design; every answer below was also read by hand.

### 6.2 Sample corpus: before and after the changes of 2026-11-10

Three synthetic files (contract, policy, workbook), 16 questions, `hybrid+entity` retrieval, Phi-4-mini
Q4_K_M. "Before" is the previous configuration: 6 threads, f16 KV cache, 4,096-token context, chunks of
about 170 words, a short prompt, 400-token answers, and a halved context when a SQL result was available.

| | Before | After |
|---|---|---|
| Correct by the automatic check | 15 of 16 | 15 of 16 |
| Correct when read by hand | 15 of 16 | 14 of 16 |
| Recall of gold passages in the context | 0.96 | 0.96 |
| Citation precision | 0.95 | 0.84 |
| Numeric groundedness | 0.99 | 0.99 |
| Generated SQL that executed | 5 of 6 | 4 of 8 |
| Latency, median / 95th percentile | 26.1 s / 52.2 s | 62.0 s / 147.3 s |
| Time to first token, median | 17.3 s | 36.2 s |
| Generation speed | 8.9 tok/s | 8.1 tok/s |
| Peak resident memory | 4.8 GB | 4.6 GB |

Reading the "after" answers by hand:

- **Format.** Every answer is bulleted and cites with tags that resolve to `[document / sheet or page]`.
  Answers carry more supporting detail than before (for example the cap next to the penalty rate).
- **Two answers were wrong.** One table question ("how many payments are pending?") answered 2 instead of 1
  after its SQL was rejected for ending in a period. One cross-format question summed the same payments
  twice and reported a negative balance. The automatic check passed both because the expected number
  appeared somewhere in the text.
- **The automatic check failed a correct refusal.** One unanswerable question was declined in the model's
  own words, which the detector did not recognize. That is the one miss in the "automatic" row.
- **Two of these three causes were then fixed** (the closing period, the refusal wording) and the three
  questions were asked again one by one: all three came out right. The double-counting answer therefore
  varies from run to run; it is a model error, not a pipeline defect.
- **The question that failed before** (does the contract price match the Excel budget?) is now answered
  correctly.
- **Filler.** About a quarter of the answers end with a sentence saying that no further information is
  available, sometimes right after giving it.

The latency increase has three sources, all consequences of the requested settings: prompts are roughly
twice as long (five to seven chunks instead of two to five, plus a longer system prompt), the quantized KV
cache reads the prompt a third slower, and answers are longer.

**Which code these tables describe.** The answer-level figures in sections 6.2 and 6.3 come from full runs
made before the last three fixes of the audit (SQL clean-up, refusal wording, ranking thinning; section 8,
findings 3, 5 and 8). The full runs were not repeated afterwards. The retrieval figures in section 6.5 were
measured after all fixes and equal the earlier ones on both corpora.

### 6.3 Mock test documents

`Test_Documents/mock`: a progress report (PDF, with sections long enough to span two 600-token chunks), a
service contract (Word) and a budget workbook with two tables (Excel). Ten questions: three on text, two on
tables, four that need two formats, one unanswerable.

| Group | n | Correct (automatic) | Recall of gold passages | Median latency |
|---|---|---|---|---|
| Text | 3 | 3 | 1.00 | 97.3 s |
| Table | 2 | 2 | 1.00 | 109.0 s |
| Cross-format | 4 | 4 | 1.00 | 114.4 s |
| Unanswerable | 1 | 1 | n/a | 84.4 s |
| **All** | 10 | 10 | 1.00 | 96.7 s |

95th-percentile latency 188 s; time to first token 74 s; 7.0 tokens/s; peak memory 4.7 GB; citation
precision 0.74; four of five generated SQL statements executed. Read by hand, all ten main answers are
right; one answer adds a false side statement (it attributes the training budget line to the wrong
contract) and three contain filler. Every cross-format question had passages from at least two formats in
its context, brought in by fusion or by the entity hop.

Prompts are longer here than on the sample corpus (1,800 to 2,800 tokens against 900 to 1,700), which is
why latency is higher. A context of seven full 600-token chunks would be about 4,500 tokens; at the measured
prompt speed that is over two minutes before the first token.

### 6.4 Desktop run on the author's test folder

The real window was driven programmatically (not shown on screen) with the real models and the main index.
It ingested the nine files of `Test_Documents` in 14 s: six of the author's own files and the three mock
files, 195 chunks, 2 Excel tables. One scanned PDF had no text layer and produced no chunks, because OCR is
not installed.

| Check | Result |
|---|---|
| Model loads during the session | 1 language model, 1 embedder |
| Engine reported by the window | 5 of 6 cores, 6,144-token context, KV cache q8_0, flash attention |
| Sockets held by the process / blocked attempts | 0 / 0 |
| Qt network or web modules imported | none |
| Question about one of the author's PDFs | answered correctly from that file, 84 s |
| Cross-format question (contract price vs. budget line) | wrong twice, right figures on the third run, 201 s (see below) |
| Process memory shown in the status bar | 4.5 to 4.9 GB |
| Start through `EdgeDoc Review.bat` | window opened under `pythonw`, 0 TCP and 0 UDP endpoints, closed cleanly |

The cross-format question was asked three times. The first answer said the amounts differ (section 8,
finding 2). After that fix the second answer still gave a wrong budget figure, because the budget row was
not in the context (finding 3). After the second fix the answer gives MXN 1,850,000 for both the contract
price and the budget line and cites the contract clause and the budget row; it does not say in so many
words that the two match. Each run took about 200 seconds, of which 70 to 90 before the first token.

### 6.5 Retrieval modes

Retrieval only, no language model, measured after all fixes. Recall is the share of gold passages present
in the context; MRR and nDCG rank them.

| Mode | Sample corpus (16 q): recall / MRR / nDCG | Mock documents (10 q): recall / MRR / nDCG |
|---|---|---|
| `dense` | 0.86 / 0.86 / 0.81 | 0.83 / 0.78 / 0.74 |
| `bm25` | 1.00 / 0.96 / 0.95 | 0.89 / 0.69 / 0.73 |
| `hybrid` | 0.96 / 0.96 / 0.93 | 0.89 / 0.83 / 0.81 |
| `hybrid+entity` (default) | 0.96 / 0.96 / 0.93 | 1.00 / 0.83 / 0.85 |

On the mock documents the entity hop raises the recall of cross-format questions from 0.75 to 1.00. On the
sample corpus keyword search alone is already at 1.00, which says more about how short and distinctive that
corpus is than about the modes. Retrieval itself takes about 10 ms per question.

## 7. Tests

`python -m pytest tests -q` runs 102 tests in about three seconds, without model files, network or display.

| File | What it covers |
|---|---|
| `test_netguard.py` | blocked connections, DNS and binds; loopback allowed; self-test |
| `test_excel.py` | table detection, merged and two-level headers, totals, units, formula evaluation, CSV |
| `test_documents.py` | PDF and Word parsing, headings, 600/100 chunking, overlap, long sentences, long tables |
| `test_store.py` | vector and BM25 search, Excel tables, SQL sandbox (writes, other tables, unknown columns) |
| `test_rag.py` | retrieval modes, entity links, routing, SQL evidence and retry, verdict SQL refused, five-chunk floor, prompt content, citations, abstention, stop, stale documents |
| `test_runtime.py` | thread cap, load-once registry under concurrency, KV-cache and flash-attention arguments, fallback |
| `test_desktop.py` | the window on Qt's offscreen platform: ingest, ask, status bar, sources, re-index, errors, no socket |
| `test_eval.py` | the scoring functions of the evaluation harness |

## 8. Audit

A review of the code after the changes of 2026-11-10. Findings that were fixed:

1. **Re-index button raised a `TypeError`.** `clicked(bool)` was connected straight to a no-argument signal.
   Fixed with an explicit call; a test now presses the button.
2. **A wrong SQL result was presented as exact.** For "does the contract price match the budget of line
   5.2?", the model wrote `CASE WHEN payment = budget THEN 'Sí' ELSE 'No'`, comparing the wrong columns. The
   query ran, its "No" was labelled an exact result, and the answer said the amounts differ. Queries that
   return a literal text verdict are now refused and retried (section 4.9). This closes one pattern, not the
   class: in the final mock run the model wrote the same comparison with `THEN 1 ELSE 0`, which cannot be
   refused without also refusing a legitimate counting idiom. A query can still run and compute the wrong
   thing, and its result is still shown to the model as exact.
3. **One table's rows could crowd the right row out of the fusion.** For the same question on the nine-file
   index, the budget row it asks about was second in the BM25 ranking and absent from the dense top twelve,
   which held ten rows of the payments table. Fused, it lost to chunks that both rankings placed in the
   middle. Each ranking is now thinned to three rows per table before the fusion (section 4.7); the row is
   then in the top five. Retrieval metrics on both gold sets are unchanged.
4. **A chunk could exceed the limit** when a sentence without punctuation had uneven token density (codes,
   numbers). The hard split now shrinks each piece until it fits.
5. **Refusals were only recognized in the fixed wording.** The bulleted prompt made the model refuse in its
   own words, which was scored and displayed as an answer. Recognition and display were fixed (section 4.10).
6. **The model registry used a non-re-entrant lock**, which would deadlock if one model's loader asked for
   another. Now re-entrant.
7. **Stale index after a settings change.** Changing the chunk size left already-indexed files untouched.
   The fingerprint now includes the chunking settings.
8. **Generated SQL ending in a period or a comment was rejected** as a syntax error. `clean_sql` now strips
   both.
9. Smaller items: an unused attribute removed, the window's thread attribute renamed so it no longer shadows
   `QObject.thread`, one English warning translated, the document list given a minimum height.

Open points, not fixed:

- **Answer quality depends on the 4-bit model following a long prompt.** It still sometimes omits a detail,
  adds a filler bullet, or contradicts itself on table questions (section 6).
- **`documents.sha256` now stores a fingerprint** (hash plus chunking settings for text documents). The
  column name is kept to avoid a schema migration.
- **Closing the window during SQL generation** cannot interrupt that step; after 20 seconds the process
  exits without waiting. Committed data is safe.
- **The chat keeps no memory between questions.**
- **No licence file.** The author has to choose one before publishing (section 11).

## 9. Limitations

- Both evaluation corpora are synthetic and small. They show that the pipeline works; they are not thesis
  results. A larger gold set on real or realistic documents is still needed, with hand-rated answers.
- Only Phi-4-mini Q4_K_M was evaluated. `evaluation/benchmark.py` exists and has not been run.
- Not exercised: OCR (Tesseract is not installed on the test machine), LibreOffice formula recalculation,
  the Docling backend, the firewall script (needs administrator rights), GPU offload.
- Vector search is exhaustive: adequate for tens of thousands of chunks.
- The index is not encrypted; use full-disk encryption on the data folder.
- No reranker.
- The air-gap verification is at socket level; no packet capture was made.

## 10. Reproduction

```powershell
python -m venv "$env:USERPROFILE\EdgeDocReview\venv"
& "$env:USERPROFILE\EdgeDocReview\venv\Scripts\Activate.ps1"
pip install -r requirements.txt -r requirements-dev.txt --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python scripts\provision.py                    # the only online step
python -m edgedoc doctor
python -m pytest tests -q
python -m evaluation.run_eval --sample
python -m evaluation.run_eval --gold evaluation\gold_test_documents.jsonl --corpus Test_Documents\mock
python run_app.py
```

## 11. Licences

| Component | Licence |
|---|---|
| llama-cpp-python / llama.cpp | MIT |
| NumPy, psutil | BSD |
| sqlite-vec | MIT / Apache-2.0 |
| pdfplumber, python-docx, openpyxl, RapidFuzz | MIT |
| PySide6 (Qt for Python) | LGPL-3.0 |
| pytest (MIT), reportlab (BSD) | development only |
| Phi-4-mini-instruct | MIT |
| granite-embedding-107m-multilingual | Apache-2.0 |

`scripts/provision.py` can also download Gemma 3 and Llama 3.1, whose licences are source-available but not
OSI-approved; they are optional and flagged in its catalogue. The repository itself has no licence file
yet. MIT or Apache-2.0 would both be compatible with every dependency above.
