# EdgeDoc Review

Reference implementation for the master's thesis *"Modelo de procesamiento en el borde (Edge AI) para la
revisión automatizada de documentos confidenciales en computadoras portátiles sin dependencia de red"*.

It answers natural-language questions about PDF, Word and Excel files using a quantized Small Language
Model that runs on the laptop's CPU. Nothing leaves the machine: no cloud API, no telemetry, no server and
no open port. The interface is a native desktop window (PySide6). The interface, prompts and generated text
are in Spanish; the code and this file are in English.

## How it works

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

One SQLite file holds the vectors, the keyword index, the Excel data as real tables, the entity links and
the metric log. The language model and the embedding model both run in-process through llama.cpp; each is
loaded once per process and reused (`edgedoc/runtime.py`).

## Project layout

```
config.toml              all settings (models, context size, chunking, retrieval mode, ...)
run_app.py               starts the desktop application under the network guard
EdgeDoc Review.bat       the same, without a console window (double-click)
app.py                   desktop interface (PySide6): document sidebar, chat, status bar
edgedoc/
  config.py              typed configuration, data-folder location, cloud-sync and consistency checks
  runtime.py             CPU budget (physical cores - 1) and the load-once model registry
  netguard.py            in-process network guard (loopback only) and open-socket report
  store.py               SQLite: chunks, vectors, FTS5, Excel tables, entities, metrics, SQL sandbox
  embeddings.py          GGUF embedder (llama.cpp) + model-free hashing baseline + sanity check
  llm.py                 GGUF language model (llama.cpp): flash attention, quantized KV cache, streaming
  ingest/
    documents.py         PDF (pdfplumber), Word (python-docx), Markdown/text, optional Docling and OCR
    excel.py             table detection, headers, totals, units, formula evaluation, text cards
    chunking.py          heading-aware chunks sized in tokens, with sentence overlap
    entities.py          gazetteer + code detection, links between formats
    pipeline.py          parse -> chunk -> embed -> store
  retrieval.py           dense + BM25 fusion, entity expansion
  router.py              text / table / hybrid routing
  sqlgen.py              text-to-SQL over the Excel tables
  rag.py                 orchestration, prompt, citations, per-query metrics
  cli.py                 doctor, ingest, ask, list, reindex, remove, reset
evaluation/
  sample_corpus.py       synthetic contract (Word), policy (PDF) and workbook (Excel)
  gold_sample.jsonl      16 questions on the sample corpus: text, table, cross-format, unanswerable
  gold_test_documents.jsonl  10 questions on the mock files in Test_Documents/mock
  run_eval.py            retrieval, answer, latency and memory metrics
  benchmark.py           models x quantization x retrieval modes, one process per model
scripts/
  provision.py           the only script that uses the network (one-time model download)
  make_test_documents.py generates the three mock files of Test_Documents/mock
  firewall_block.ps1     Windows Firewall rule: block outbound traffic for the interpreter
Test_Documents/          test workspace: mock/ holds the generated PDF, Word and Excel files; anything else
                         you put here stays on your machine (git-ignored)
tests/                   102 tests; they need no model files and no display
docs/TECHNICAL_REPORT.md components, settings, measurements, evaluation and audit in detail
```

## Setup

Requires 64-bit Python 3.12 or newer (the pinned NumPy does not install on older versions; the system was
verified with 3.13). Hardware and operating-system requirements are in
[Installing on another machine](#installing-on-another-machine). Models and the index live in a **data folder**, by default `~/EdgeDocReview`
(override with `paths.home` or the `EDGEDOC_HOME` variable). Keep it outside OneDrive, Dropbox or Google
Drive: a synced folder would upload the index of your confidential documents. `python -m edgedoc doctor`
checks this.

**Phase 1, online, once** (PowerShell):

```powershell
python -m venv "$env:USERPROFILE\EdgeDocReview\venv"
& "$env:USERPROFILE\EdgeDocReview\venv\Scripts\Activate.ps1"
pip install -r requirements.txt -r requirements-dev.txt --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python scripts\provision.py                 # embedding model + Phi-4-mini Q4_K_M, checksums verified
python scripts\provision.py --list          # other models and quantization levels
```

To install on a machine that has never been online, add `--wheelhouse` to the provisioning command, copy
the data folder and the project by USB, and install with
`pip install --no-index --find-links "$env:USERPROFILE\EdgeDocReview\wheelhouse" -r requirements.txt`.

**Phase 2, offline, always:**

```powershell
python -m edgedoc doctor                    # installation, model checksums, network guard, CPU budget
python run_app.py                           # desktop application (or double-click "EdgeDoc Review.bat")
```

Command line equivalents:

```powershell
python scripts\make_test_documents.py       # (re)create the mock PDF, Word and Excel files
python -m edgedoc ingest Test_Documents
python -m edgedoc ask "¿El precio del contrato CS-2025-031 coincide con el presupuesto aprobado de la partida 5.2?"
python -m edgedoc list
python -m edgedoc reindex                   # after changing ingest.chunk_tokens or ingest.overlap_tokens
python -m edgedoc reset --yes               # empty the index
python -m pytest tests -q
```

## Installing on another machine

**Can the project be downloaded and run on any machine? No, not on any machine.** It runs on a 64-bit PC
that meets the requirements below, and it needs an internet connection once, during setup. It has been
verified on a single computer (Windows 11, Intel Core i5-9500, 16 GB RAM, Python 3.13). Everything else in
this section that is marked "expected" follows from the dependencies and the measurements but was not tested.

The repository contains the code, the tests and three mock documents. It does not contain the models
(2.6 GB), which `scripts/provision.py` downloads and checks against pinned SHA-256 values, nor any index:
each installation builds its own from the documents you add.

### Requirements

| | Verified | Expected to work, not tested |
|---|---|---|
| Operating system | Windows 11, 64-bit | Windows 10 64-bit; Linux and macOS (see below) |
| Python | 3.13 | 3.12 or newer, 64-bit |
| Processor | x86-64, 6 physical cores | 4 physical cores or more; fewer cores work but answers take longer |
| Memory | 16 GB | 8 GB with little else open: the process peaks at 4.6 to 4.9 GB |
| Free disk space | about 4 GB (models 2.6 GB, Python environment 0.5 GB, index, results) | |
| Graphics card | none | none; it is not used by default |
| Network | only for phase 1 of the setup | |

### Procedure on a supported Windows PC

1. Install 64-bit Python 3.12 or newer from python.org.
2. Download this repository: `git clone`, or *Code → Download ZIP* on GitHub and extract it. The project
   folder may be anywhere; the data folder (`~/EdgeDocReview`) must stay outside cloud-synced folders.
3. With internet access, run the phase 1 commands of [Setup](#setup). They create the environment,
   install the dependencies and download the two models (about 2.6 GB).
4. Disconnect the network, or run `scripts\firewall_block.ps1` as administrator.
5. Run `python -m edgedoc doctor`. It must end with "Resultado: todo en orden."
6. Start the application with `python run_app.py` or by double-clicking `EdgeDoc Review.bat`, and add your
   documents in the sidebar.

For a computer that must never be online, do steps 1 to 3 on a connected computer with the same operating
system and the same Python version, adding `--wheelhouse` to the provisioning command. Then copy the project
and the data folder by USB and install with the `pip install --no-index` command shown in Setup. The wheels
are specific to the operating system and Python version, which is why the two computers must match.

### Linux and macOS (not tested)

The Python code has no Windows-only dependency, and every dependency publishes Linux and macOS builds. The
two Windows-specific files are the `.bat` launcher and the firewall script. The expected procedure is:

```bash
python3 -m venv ~/EdgeDocReview/venv
source ~/EdgeDocReview/venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python scripts/provision.py
python -m edgedoc doctor
python run_app.py
```

If no prebuilt llama-cpp-python wheel exists for the platform, pip compiles llama.cpp from source, which
needs a C/C++ compiler and CMake. On Linux, Qt also needs the system libraries of the desktop session (on
Debian and Ubuntu, `libxcb-cursor0` and `libegl1`). The operating-system layer of the air gap has to be
provided by hand: disable the adapter, or write the equivalent outbound firewall rule for the interpreter.

### Where it will not run as it is, and what would have to be done

| Situation | What has to be done |
|---|---|
| Less than 8 GB of RAM | Use a smaller model: `python scripts\provision.py --llm qwen2.5-1.5b`, then set `llm.model` in `config.toml`. Answer quality with that model was not evaluated. |
| Python older than 3.12 | Install a newer Python next to the old one and create the environment with it. |
| A processor or operating system without a prebuilt llama-cpp-python wheel (ARM Windows, old x86 processors, some Linux distributions) | Remove `--only-binary=llama-cpp-python` from the install command so that pip compiles it, with a C/C++ compiler and CMake installed. |
| 32-bit systems, phones, tablets, Chromebooks | Not supported. The model needs a 64-bit address space and the interface is a desktop window; a port would be a separate project. |
| Users who cannot use a terminal | The project has no installer. One would have to be built: a packaged executable (for example with PyInstaller or Briefcase) shipped together with the model files, so that setup becomes copy and double-click. |
| An organization that forbids any internet access, even once | Prepare the wheelhouse and the data folder on an outside computer with the same operating system and Python version, verify the checksums, and bring both in on removable media. |
| Users who do not read Spanish | The interface, the prompts and the answers are in Spanish. The Spanish texts in `app.py` and in the `edgedoc` package (prompts, router keywords, abstention patterns, messages) would have to be translated. |

## The desktop application

`app.py` is a Qt Widgets window; there is no web server and no browser.

- **Sidebar.** Add files or a whole folder (PDF, Word, Excel, CSV, text), or drag them onto the window.
  Files are indexed where they are; nothing is copied. The list shows every indexed document; remove one or
  empty the index. Below it: the retrieval mode, the SQL switch and the description of the loaded engine.
- **Chat.** Answers stream in as they are generated and can be stopped. Every source tag the model writes is
  shown as a `[document / sheet or page]` reference; clicking one opens the list of sources with the passage,
  how it was retrieved and, for Excel questions, the SQL that ran.
- **Status bar.** Current state, inference latency (a live counter while generating; then total time, time
  to first token and tokens/s of the last answer), resident memory of the process and system RAM use, CPU
  share, and the network state (open sockets and blocked attempts).

All work runs on one background thread that owns the pipeline, so the window stays responsive. The two
models are loaded when the window opens and stay in memory until it closes.

## Models

| Role | Default | License | Size |
|---|---|---|---|
| Language model | Phi-4-mini-instruct, Q4_K_M | MIT | 2.5 GB |
| Embeddings | granite-embedding-107m-multilingual, Q8_0 (384 dimensions) | Apache-2.0 | 121 MB |

`scripts/provision.py --list` also offers Qwen3-4B and Qwen2.5-1.5B (Apache-2.0), Gemma 3 4B and
Llama 3.1 8B (source-available licenses that are not OSI-approved), each in Q4_K_M, Q5_K_M and Q8_0, plus
`bge-small-en` (English only) and `bge-m3` (heavier) embedders. To switch, download the file and set
`llm.model` or `embeddings.model` in `config.toml`. Changing the embedding model requires
`python -m edgedoc reset --yes` and re-ingesting; the system refuses to mix vectors from two models.

## Engine settings

| Setting (`config.toml`) | Default | What it does |
|---|---|---|
| `llm.n_threads` | `0` | Threads for llama.cpp. `0` means physical cores minus one; a larger value is capped to that limit, so one core always stays free. |
| `llm.kv_cache_type` | `"q8_0"` | Precision of the attention (KV) cache: `f16`, `q8_0` or `q4_0`. Quantizing it saves memory and slows prompt reading on CPU (see the measurements below). |
| `llm.flash_attn` | `true` | Flash attention; llama.cpp requires it for a quantized KV cache. If the build rejects the combination, the loader falls back to `f16` and reports it. |
| `llm.n_ctx` | `6144` | Context window. It must hold `retrieval.k_final` chunks of `ingest.chunk_tokens` plus the answer; `doctor` warns when it does not. |
| `llm.max_tokens` | `640` | Maximum length of an answer. |
| `ingest.chunk_tokens` / `overlap_tokens` | `600` / `100` | Size of a text chunk and the tokens repeated at the start of the next one, measured with the embedding model's tokenizer. The overlap is made of whole sentences and never crosses a heading. |
| `retrieval.k_final` | `5` | Chunks placed in the prompt. Five is the floor: a smaller value is raised to five on every route. |

A 600-token chunk is longer than the embedding model's 512-token window. Such a chunk is embedded in
overlapping parts whose vectors are averaged, so its tail still counts in dense retrieval.

The model cites sources with short tags (`[S1]`), which a small model copies reliably; the application then
replaces each tag with the exact `[document / sheet or page]` reference, so a reference cannot be misquoted.

## The air-gap guarantee, layer by layer

1. **No network code paths.** Inference is in-process (llama.cpp); storage is a local file; the interface
   is a native window that opens no socket. The only script that downloads anything is
   `scripts/provision.py`, which never imports the application.
2. **Network guard** (`edgedoc/netguard.py`). Installed before Qt and the models are loaded. Name resolution,
   `connect`, `sendto` and `bind` raise `AirGapViolation` unless the target is loopback. Blocked attempts are
   logged and shown in the status bar, together with the number of sockets the process holds (zero).
3. **Offline switches.** `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` and `DO_NOT_TRACK` are forced on. The
   application loads only QtCore, QtGui and QtWidgets; Qt's network and web modules are never imported.
4. **Operating system.** The guard cannot stop native code that opens its own socket, so the authoritative
   layer is the OS: disable the network adapter, or run `scripts\firewall_block.ps1` as administrator.
5. **Model provenance.** Every model is pinned to a SHA-256 and re-verified by `doctor`.
6. **Generated SQL is sandboxed.** One `SELECT`, read-only connection, an authorizer that allows reading only
   the Excel-derived tables, and a step budget. A query that returns a verdict (`CASE … THEN 'Sí'`) instead
   of table data is refused.

## Evaluation

```powershell
python -m evaluation.run_eval --sample                                   # synthetic corpus, default model
python -m evaluation.run_eval --sample --no-generate --modes dense bm25 hybrid hybrid+entity
python -m evaluation.run_eval --sample --kv-cache f16                    # ablation: unquantized KV cache
python -m evaluation.run_eval --gold evaluation\gold_test_documents.jsonl --corpus Test_Documents\mock
python -m evaluation.run_eval --gold my_gold.jsonl --corpus C:\docs      # your own corpus and questions
python -m evaluation.benchmark --sample --models microsoft_Phi-4-mini-instruct-Q4_K_M.gguf microsoft_Phi-4-mini-instruct-Q8_0.gguf
```

Each run writes `per_question.csv` and `summary.json` to `<data folder>/results/`, including the hardware
description and the engine settings. Metrics:

| Objective | Metric | Where it is measured |
|---|---|---|
| Inference latency | per-stage seconds, time to first token, tokens/s, p50/p95 | `Recorder.stage` around every stage; llama.cpp stream timing |
| Memory | peak resident memory per stage (50 ms sampler) | `edgedoc/metrics.py` |
| Retrieval accuracy | hit rate, recall, MRR, nDCG, recall@10 | `evaluation/run_eval.py` against gold passages |
| Answer quality | accuracy by question type, abstention on unanswerable questions, citation precision, numeric groundedness | `evaluation/run_eval.py` |

The gold-file format is documented at the top of `evaluation/run_eval.py`.

### Reference runs

Phi-4-mini Q4_K_M, `hybrid+entity` retrieval, default settings, CPU only. Laptop: Intel Core i5-9500
(6 cores), 16 GB RAM, no discrete GPU, Windows 11.

| Corpus | Questions | Correct (automatic) | Correct (read by hand) | Median latency | 95th pct. | First token | Peak memory |
|---|---|---|---|---|---|---|---|
| Sample (`--sample`) | 16 | 15 | 14 | 62 s | 147 s | 36 s | 4.6 GB |
| Mock test documents | 10 | 10 | 10, one with a false side statement | 97 s | 188 s | 74 s | 4.7 GB |

Generation runs at 7 to 8 tokens/s. What the runs show beyond the totals:

- **The engine settings trade speed for memory.** On this CPU the `q8_0` KV cache saves about 340 MB and
  reads the prompt a third slower; five threads are as fast as six. With `kv_cache_type = "f16"` the first
  token arrives about a third sooner.
- **Deeper context costs latency.** With five to seven chunks of up to 600 tokens and the longer prompt, the
  median answer on the sample corpus takes 62 s. The earlier configuration (two to five shorter chunks,
  short prompt) took 26 s on the same questions and was right, read by hand, on 15 of 16.
- **The automatic check is lenient.** It passed two wrong answers on the sample corpus because the expected
  number appeared somewhere in the text. Read the answers before quoting an accuracy figure.
- **Text-to-SQL is the weak point.** Half of the generated statements on the sample corpus did not execute,
  and one that executes can still compute the wrong thing. Answers then rely on the retrieved rows.
- **These corpora are synthetic and small.** The numbers are a smoke test, not a thesis result.
- **The table predates three small fixes** (SQL clean-up, refusal wording, ranking of table rows). The full
  runs were not repeated after them; retrieval metrics were, and did not change.

Details, the per-setting measurements and the audit are in [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md).

## Use cases

The system is meant for one person reviewing a bounded set of documents that must not leave the computer.
None of the cases below was validated with real users or real documents; they are the situations the design
targets.

- **Contract and budget review.** Checking whether the amounts, dates and penalties of a contract (Word or
  PDF) agree with the budget and payment sheets (Excel). This is the cross-format case the mock documents
  reproduce.
- **Audit and compliance.** Locating the clause, policy paragraph or table row that supports a finding, with
  the exact document and page or cell range to quote in the working papers.
- **Regulated or privileged material.** Legal files, clinical-administrative records, personnel files and
  financial statements that policy or law forbids uploading to a cloud service.
- **Work without connectivity.** Field inspections, secure rooms, travel, or sites where the network is
  absent or not trusted.
- **Embargoed or sensitive research material.** Unpublished results, tender documents under evaluation, or
  source documents that a journalist or researcher has to keep confidential.
- **A reproducible test bench.** Comparing small models, quantization levels and retrieval modes on one
  laptop, with latency and memory recorded per stage.

Where it does not fit:

- Interactive conversation: an answer takes one to three minutes on the reference machine.
- Large archives (millions of passages), shared indexes or several users at once.
- Decisions taken without a person reading the cited sources. The model makes mistakes; the references are
  there so that every statement can be checked.
- Calculations over large tables whose result nobody verifies against the SQL that produced it.

## Limitations

**Speed and hardware**

- An answer takes one to three minutes on a 6-core CPU without a graphics card: the median was 62 s on the
  sample corpus and 97 s on the mock documents, and the first word appears after 36 to 74 s.
- Memory is dominated by the model file. The process needs 4.6 to 4.9 GB whatever the cache setting, so the
  only real lever for a smaller footprint is a smaller model.
- Verified on one Windows 11 computer only (see [Installing on another machine](#installing-on-another-machine)).
- Vector search is exhaustive. That is fine for tens of thousands of chunks, not for millions.

**Answer quality**

- The 4-bit model sometimes leaves out a detail, adds a filler sentence or contradicts itself on table
  questions. On the sample corpus 14 of 16 answers were right when read by hand.
- Text-to-SQL is unreliable: half of the generated statements on the sample corpus did not execute. A query
  that returns a text verdict is refused, but one that encodes a wrong comparison as numbers cannot be detected.
- The chat keeps no memory between questions: each question is answered on its own.
- No reranker is included; `retrieval.py` is where one would be added as an ablation.
- The interface, prompts and answers are in Spanish only.

**Documents and formats**

- Scanned PDFs need Tesseract plus `pytesseract`; without them such pages are reported and skipped.
- Legacy `.xls` and `.doc` files must be saved as `.xlsx` and `.docx` first.
- PDF headings are inferred from the text, not from the layout; the optional Docling backend does better on
  complex layouts but loses page numbers and was not exercised in the verification runs.
- Formulas with no cached value are computed by a small evaluator (arithmetic, SUM, AVERAGE, MIN, MAX, COUNT,
  ROUND, ABS, PRODUCT). Anything else needs LibreOffice installed, or opening and saving the file in Excel.
- Tables with more than `ingest.max_row_cards` rows are answered through SQL only for the rows beyond the cap.
- Images and charts embedded in documents are ignored; only text and tables are indexed.

**Security**

- The index is not encrypted. Use full-disk encryption (BitLocker or VeraCrypt) on the data folder.
- The in-process network guard covers Python code. Native code could open its own socket, so the binding
  guarantee is the operating-system layer (adapter off or firewall rule), which the user has to apply.
- There are no user accounts or access control: whoever can open the data folder can read the index.

**Evidence**

- The sample and mock corpora are synthetic and small (26 questions in total). They show that the pipeline
  works; thesis conclusions need a larger gold set built on real or realistic documents.
- The automatic scorer is lenient: it passed two wrong answers. Accuracy figures must be read by hand.
- OCR, LibreOffice, Docling, the firewall script, GPU offload and `evaluation/benchmark.py` exist in the code
  but were not exercised in the verification runs.

## Future work

Ordered by how directly each item addresses a measured weakness.

1. **Cut latency.** Offload layers to an integrated or discrete GPU (`llm.n_gpu_layers` exists but was never
   measured), and choose the number of chunks per question instead of always sending at least five: with the
   earlier, shorter context the median answer on the same questions took 26 s.
2. **Make table answers trustworthy.** Tie the generated SQL more tightly to the real table and column names, check the
   result against the retrieved rows before showing it, and detect comparisons encoded as numbers.
3. **Evaluate on real material.** A gold set of at least a hundred questions on realistic documents, answers
   scored by people, and the model and quantization comparison that `evaluation/benchmark.py` is prepared for
   (Phi-4-mini, Qwen3-4B, Qwen2.5-1.5B at Q4, Q5 and Q8).
4. **Add a reranker** as a retrieval ablation, and measure whether it lets fewer chunks reach the model.
5. **Package an installer** (one executable plus the model files) so that setup needs no terminal, and verify
   Linux and macOS.
6. **Encrypt the index** at rest (for example SQLCipher) instead of relying on disk encryption.
7. **Bundle OCR** for scanned documents and read legacy `.xls` and `.doc` files directly.
8. **Conversation memory**: let a follow-up question refer to the previous answer.
9. **Approximate vector search** for corpora beyond tens of thousands of chunks.
10. **Interface language**: move the Spanish texts to resource files so that other languages can be added.

## Conclusions

These conclusions describe what the implementation and its test runs show. They rest on two small synthetic
corpora and one computer, so they are preliminary and are not the conclusions of the thesis.

1. **Offline document review on an ordinary PC is feasible.** A 3.8-billion-parameter model quantized to
   4 bits answers questions that combine a PDF, a Word contract and an Excel workbook using only the CPU and
   under 5 GB of memory. During the runs the process held no network socket and the guard recorded no
   blocked attempt.
2. **The price is time, not memory.** Answers arrive in one to three minutes. Asking for deeper answers
   (more and longer passages, a stricter prompt) raised the median from 26 s to 62 s on the same questions
   without improving correctness (15 of 16 before, 14 of 16 after, read by hand); what improved is structure
   and traceability: bulleted answers with an exact reference after each statement.
3. **Engine tuning has small effects on this hardware.** Leaving one core free costs no speed. Quantizing the
   attention cache saves about 340 MB of a 4.6 GB process and reads the prompt a third slower. Model size and
   quantization level decide the footprint; the cache settings do not.
4. **Retrieval across formats depends on the entity links.** On the mock documents, recall on cross-format
   questions rose from 0.75 to 1.00 when the retriever followed the codes shared between files (contract
   numbers, budget lines). Keyword search alone was already strong on these small corpora because the
   questions name those codes.
5. **Reasoning over tables is the weakest link.** The small model writes SQL that often fails or computes the
   wrong thing, and it can misread rows placed in its context. The system is useful as an assistant that
   finds and cites the evidence; it is not reliable as the final judge of a comparison.
6. **Citations are what make the result usable.** Because every statement carries a reference that the
   application, not the model, resolves to a document and page or cell range, a wrong answer can be caught
   by opening the source. Human review of those sources remains part of the intended workflow.
